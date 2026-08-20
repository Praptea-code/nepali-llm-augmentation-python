"""
Groq-only generation for all 8 classes (news, sports, others + formerly Gemini classes).
Resumable: skips classes that already hit target via count_existing().
Stops cleanly at TPD wall (200K tokens/day) and RPD wall (1K requests/day).
"""

import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, date

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.config import get_groq_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt_short.md")
TRAIN_3K_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_3k.csv")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_groq.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "full_generation_log.csv")

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

with open(LABEL_MAP_PATH) as f:
    label_map = json.load(f)
ID_TO_LABEL = {int(k): v for k, v in label_map["ID_TO_LABEL"].items()}

import pandas as pd
df = pd.read_csv(TRAIN_3K_PATH)
class_counts = df["label"].value_counts().sort_index()
CLASSES = [ID_TO_LABEL[i] for i in sorted(int(x) for x in df["label"].unique())]

SYNTHETIC_TARGETS = {}
for label_id, real_n in class_counts.items():
    SYNTHETIC_TARGETS[ID_TO_LABEL[label_id]] = max(1, real_n // 2)

GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK = "openai/gpt-oss-20b"
GROQ_DELAY = 60
GROQ_TPD_LIMIT = 200_000
GROQ_RPD_LIMIT = 1000
GROQ_EST_TOKENS_PER_CALL = 7300
BATCH_SIZE = 15
RETRY_DELAY = 10

DAILY_STATE_PATH = os.path.join(PROJECT_ROOT, "logs", "groq_daily_state.json")


class DailyLimit:
    def __init__(self):
        self.calls_today = 0
        self.tokens_today = 0
        self._load()

    def _load(self):
        if os.path.exists(DAILY_STATE_PATH):
            with open(DAILY_STATE_PATH) as f:
                state = json.load(f)
            if state.get("date") == date.today().isoformat():
                self.calls_today = state.get("calls", 0)
                self.tokens_today = state.get("tokens", 0)
                return
        self.calls_today = 0
        self.tokens_today = 0

    def _save(self):
        with open(DAILY_STATE_PATH, "w") as f:
            json.dump({"date": date.today().isoformat(),
                        "calls": self.calls_today,
                        "tokens": self.tokens_today}, f)

    def record(self):
        self.calls_today += 1
        self.tokens_today += GROQ_EST_TOKENS_PER_CALL
        self._save()

    def can_call(self):
        if self.calls_today >= GROQ_RPD_LIMIT:
            return False, f"RPD wall: {self.calls_today}/{GROQ_RPD_LIMIT}"
        if self.tokens_today + GROQ_EST_TOKENS_PER_CALL > GROQ_TPD_LIMIT:
            return False, f"TPD wall: {self.tokens_today + GROQ_EST_TOKENS_PER_CALL}/{GROQ_TPD_LIMIT}"
        return True, ""

    def report(self):
        return (f"calls={self.calls_today}, "
                f"RPD={self.calls_today}/{GROQ_RPD_LIMIT}, "
                f"TPD={self.tokens_today}/{GROQ_TPD_LIMIT}")


def log_request(model, class_name, n_examples, success, error=""):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(), "groq", model, class_name,
            n_examples, success, error,
        ])


def extract_json_array(text):
    text = text.strip()
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return []


def count_existing():
    if not os.path.exists(OUTPUT_PATH):
        return Counter()
    counts = Counter()
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts[rec.get("label", rec.get("class", "?"))] += 1
    return counts


def call_groq(prompt):
    import requests
    api_key = get_groq_key()
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    for model in [GROQ_MODEL, GROQ_MODEL_FALLBACK]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.9,
            "max_tokens": 4096,
        }
        for attempt in range(3):
            resp = requests.post(url, json=payload, headers=headers, timeout=120)
            if resp.status_code == 429:
                try:
                    msg = resp.json().get("error", {}).get("message", "")
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    wait = float(m.group(1)) + 2 if m else RETRY_DELAY
                except Exception:
                    wait = RETRY_DELAY
                print(f"      Rate limited on {model}, waiting {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code == 413:
                break
            if resp.ok:
                return resp.json()["choices"][0]["message"]["content"]
            resp.raise_for_status()
    raise Exception("Groq failed on all models after retries")


# ── Print plan ──
existing = count_existing()
print("=" * 60)
print("GROQ-ONLY GENERATION PLAN")
print("=" * 60)
print(f"  Model: {GROQ_MODEL} / {GROQ_MODEL_FALLBACK} (fallback)")
print(f"  Delay: {GROQ_DELAY}s  |  TPD: {GROQ_TPD_LIMIT:,}  |  RPD: {GROQ_RPD_LIMIT}")
print(f"  Est tokens/call: {GROQ_EST_TOKENS_PER_CALL}  |  Max calls/day: {GROQ_TPD_LIMIT // GROQ_EST_TOKENS_PER_CALL}")
print()
total_target = 0
total_remaining = 0
for cls in CLASSES:
    have = existing.get(cls, 0)
    target = SYNTHETIC_TARGETS[cls]
    need = max(0, target - have)
    calls = (need + BATCH_SIZE - 1) // BATCH_SIZE if need > 0 else 0
    total_target += target
    total_remaining += need
    status = "DONE" if need == 0 else f"{need} remaining ({calls} calls)"
    print(f"  {cls:>15s}: {have:>4d}/{target:<4d}  {status}")
total_calls = (total_remaining + BATCH_SIZE - 1) // BATCH_SIZE
print(f"\n  TOTAL remaining: {total_remaining} examples → {total_calls} calls")
print(f"  Fits in 1 day? {'YES' if total_calls <= GROQ_TPD_LIMIT // GROQ_EST_TOKENS_PER_CALL else 'NO'}")
print("=" * 60)

# ── Run ──
daily = DailyLimit()
total_generated = 0
api_calls_made = 0

for class_name in CLASSES:
    ok, reason = daily.can_call()
    if not ok:
        print(f"\n*** DAILY LIMIT: {reason} ***", flush=True)
        print("Remaining classes will resume tomorrow.\n", flush=True)
        break

    existing = count_existing()
    target = SYNTHETIC_TARGETS[class_name]
    already = existing.get(class_name, 0)
    if already >= target:
        print(f"  {class_name}: already {already}/{target}, skipping.")
        continue

    calls_needed = (target - already + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"\n{'='*50}")
    print(f"  Generating: {class_name} (have {already}, need {target}, {calls_needed} calls)")
    print(f"{'='*50}")

    for call_idx in range(1, calls_needed + 1):
        ok, reason = daily.can_call()
        if not ok:
            print(f"\n  *** DAILY LIMIT HIT: {reason} ***", flush=True)
            print(f"  Stopping {class_name} at {call_idx-1}/{calls_needed} calls.", flush=True)
            print(f"  Re-run tomorrow to resume.\n", flush=True)
            break

        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += f"\n\nGenerate exactly {BATCH_SIZE} examples as a JSON array."

        success = False
        error_msg = ""
        n_saved = 0

        for attempt in range(1, 4):
            try:
                raw = call_groq(prompt)
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                print(f"  [{class_name}] [{call_idx}/{calls_needed}] "
                      f"FAILED (attempt {attempt}): {str(e)[:80]}", flush=True)
                if attempt < 3:
                    time.sleep(RETRY_DELAY)

        if success:
            examples = extract_json_array(raw)
            with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
                for ex in examples:
                    if isinstance(ex, dict) and "text" in ex:
                        ex["label"] = class_name
                        ex["class"] = class_name
                        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        n_saved += 1
            total_generated += n_saved
            print(f"  [{class_name}] [{call_idx}/{calls_needed}] "
                  f"OK - saved {n_saved}  [{daily.report()}]", flush=True)

        log_request(GROQ_MODEL, class_name, n_saved, success, error_msg)
        daily.record()
        api_calls_made += 1

        time.sleep(GROQ_DELAY)

    ok, reason = daily.can_call()
    if not ok:
        print(f"\n  *** DAILY LIMIT REACHED: {reason} ***", flush=True)
        break

# ── Final summary ──
print(f"\n{'='*60}")
print("SESSION COMPLETE")
print(f"{'='*60}")
print(f"  API calls made today: {api_calls_made}")
print(f"  Daily usage: {daily.report()}")
print()
final = count_existing()
for cls in CLASSES:
    t = SYNTHETIC_TARGETS[cls]
    done = "DONE" if final.get(cls, 0) >= t else "PENDING"
    print(f"  {cls:>15s}: {final.get(cls, 0):>4d} / {t:<4d}  [{done}]")
print(f"  {'TOTAL':>15s}: {sum(final.values())} / {total_target}")
remaining = total_target - sum(final.values())
if remaining > 0:
    print(f"\n  {remaining} examples remaining — re-run tomorrow to continue.")
print(f"{'='*60}")
