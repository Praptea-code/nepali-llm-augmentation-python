"""
Dual-provider generation: Groq (large classes) + Gemini (small classes)
in parallel threads. Each writes to its own output file.

Daily limits enforced per-provider:
  Groq:   200K TPD (tokens/day), 1K RPD → ~27 calls/day at ~7.3K tokens/call
  Gemini: 20 RPD  (requests/day)

On hitting a daily wall, the provider stops cleanly and reports remaining work.
Re-run the script tomorrow to resume (count_existing skips completed classes).
"""

import csv
import json
import os
import re
import sys
import time
import threading
from collections import Counter
from datetime import datetime, date

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.config import get_groq_key, get_gemini_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt_short.md")
TRAIN_3K_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_3k.csv")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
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

# ── Per-class synthetic targets (50% of real count from 3k subsample) ──
SYNTHETIC_TARGETS = {}
for label_id, real_n in class_counts.items():
    SYNTHETIC_TARGETS[ID_TO_LABEL[label_id]] = max(1, real_n // 2)

# ── Provider assignments ──
GROQ_CLASSES = {"News", "Sports", "Others"}
GEMINI_CLASSES = {"Opinion", "Feature", "Entertainment", "Diaspora", "World"}

GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK = "openai/gpt-oss-20b"
GROQ_DELAY = 60
GROQ_TPD_LIMIT = 200_000
GROQ_RPD_LIMIT = 1000
GROQ_EST_TOKENS_PER_CALL = 7300  # prompt + max_tokens response

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_DELAY = 12
GEMINI_RPD_LIMIT = 20

BATCH_SIZE = 15
RETRY_DELAY_GROQ = 10
GEMINI_BACKOFF_INITIAL = 15
GEMINI_BACKOFF_MAX = 180
GEMINI_BACKOFF_FACTOR = 2

# ── Output paths ──
OUTPUT_GROQ = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_groq.jsonl")
OUTPUT_GEMINI = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_gemini.jsonl")
os.makedirs(os.path.dirname(OUTPUT_GROQ), exist_ok=True)

# ── Daily limit tracker (not truncated on re-run for resumability) ──
class DailyLimit:
    def __init__(self, name, max_rpd=None, max_tpd=None, tokens_per_call=None):
        self.name = name
        self.max_rpd = max_rpd
        self.max_tpd = max_tpd
        self.tokens_per_call = tokens_per_call
        self.calls_today = 0
        self.tokens_today = 0
        self._load_from_log()

    def _log_path(self):
        return os.path.join(PROJECT_ROOT, "logs", f"{self.name.lower()}_daily_state.json")

    def _load_from_log(self):
        path = self._log_path()
        if os.path.exists(path):
            with open(path) as f:
                state = json.load(f)
            if state.get("date") == date.today().isoformat():
                self.calls_today = state.get("calls", 0)
                self.tokens_today = state.get("tokens", 0)
                return
        self.calls_today = 0
        self.tokens_today = 0

    def _save(self):
        with open(self._log_path(), "w") as f:
            json.dump({
                "date": date.today().isoformat(),
                "calls": self.calls_today,
                "tokens": self.tokens_today,
            }, f)

    def record_call(self, tokens_used=None):
        self.calls_today += 1
        if tokens_used and self.tokens_per_call:
            self.tokens_today += tokens_used
        elif self.tokens_per_call:
            self.tokens_today += self.tokens_per_call
        self._save()

    def can_call(self):
        if self.max_rpd and self.calls_today >= self.max_rpd:
            return False, f"RPD wall: {self.calls_today}/{self.max_rpd}"
        if self.max_tpd and self.tokens_today + self.tokens_per_call > self.max_tpd:
            return False, f"TPD wall: {self.tokens_today + self.tokens_per_call}/{self.max_tpd}"
        return True, ""

    def report(self):
        parts = [f"calls={self.calls_today}"]
        if self.max_rpd:
            parts.append(f"RPD={self.calls_today}/{self.max_rpd}")
        if self.max_tpd:
            parts.append(f"TPD={self.tokens_today}/{self.max_tpd}")
        return ", ".join(parts)


def log_request(provider, model, class_name, n_examples, success, error=""):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(), provider, model, class_name,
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


def count_existing(path):
    if not os.path.exists(path):
        return Counter()
    counts = Counter()
    with open(path, encoding="utf-8") as f:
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
                    wait = float(m.group(1)) + 2 if m else RETRY_DELAY_GROQ
                except Exception:
                    wait = RETRY_DELAY_GROQ
                print(f"      [GROQ] Rate limited on {model}, waiting {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            if resp.status_code == 413:
                break
            if resp.ok:
                return resp.json()["choices"][0]["message"]["content"]
            resp.raise_for_status()
    raise Exception("Groq failed on all models after retries")


def call_gemini(prompt):
    import requests
    api_key = get_gemini_key()
    url = GEMINI_URL.format(model=GEMINI_MODEL) + "?key=" + api_key
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.9,
            "topP": 0.95,
            "maxOutputTokens": 4096,
        },
    }
    wait = GEMINI_BACKOFF_INITIAL
    for attempt in range(1, 7):
        resp = requests.post(url, json=payload, timeout=120)
        if resp.status_code == 200:
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        if resp.status_code in (429, 503):
            if resp.status_code == 429:
                try:
                    err = resp.json().get("error", {})
                    details = err.get("details", [{}])
                    if isinstance(details, list):
                        for detail in details:
                            retry_after = detail.get("retryDelay")
                            if retry_after:
                                wait = max(wait, float(retry_after.rstrip("s")) + 2)
                                break
                except Exception:
                    pass
            print(f"      [GEMINI] {'Rate limited' if resp.status_code == 429 else '503'} "
                  f"(attempt {attempt}/6), waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
            wait = min(wait * GEMINI_BACKOFF_FACTOR, GEMINI_BACKOFF_MAX)
            continue
        resp.raise_for_status()
    raise Exception(f"Gemini API failed after 6 retries (last status {resp.status_code})")


def generate_for_class(provider_fn, output_path, provider_name, model_name,
                       class_name, target, daily_limit, lock):
    existing = count_existing(output_path)
    already = existing.get(class_name, 0)
    if already >= target:
        print(f"  [{provider_name}] {class_name}: already has {already}, skipping.", flush=True)
        return

    calls_needed = (target - already + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"\n  [{provider_name}] Generating: {class_name} "
          f"(have {already}, need {target}, {calls_needed} calls)", flush=True)

    saved_total = 0
    daily_wall_hit = False
    for call_idx in range(1, calls_needed + 1):
        ok, reason = daily_limit.can_call()
        if not ok:
            print(f"\n  [{provider_name}] *** DAILY LIMIT HIT: {reason} ***", flush=True)
            print(f"  [{provider_name}] Stopping {class_name} at {call_idx-1}/{calls_needed} calls.", flush=True)
            print(f"  [{provider_name}] Re-run tomorrow to resume (count_existing handles this).", flush=True)
            daily_wall_hit = True
            break

        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += f"\n\nGenerate exactly {BATCH_SIZE} examples as a JSON array."

        success = False
        error_msg = ""
        n_saved = 0

        for attempt in range(1, 4):
            try:
                raw = provider_fn(prompt)
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                print(f"    [{provider_name}] {class_name} [{call_idx}/{calls_needed}] "
                      f"FAILED (attempt {attempt}): {str(e)[:80]}", flush=True)
                if attempt < 3:
                    time.sleep(RETRY_DELAY_GROQ if provider_name == "GROQ" else 15)

        if success:
            examples = extract_json_array(raw)
            with lock:
                with open(output_path, "a", encoding="utf-8") as f:
                    for ex in examples:
                        if isinstance(ex, dict) and "text" in ex:
                            ex["label"] = class_name
                            ex["class"] = class_name
                            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                            n_saved += 1
            saved_total += n_saved
            print(f"    [{provider_name}] {class_name} [{call_idx}/{calls_needed}] "
                  f"OK - saved {n_saved}  [{daily_limit.report()}]", flush=True)

        log_request(provider_name.lower(), model_name, class_name, n_saved, success, error_msg)
        daily_limit.record_call(GROQ_EST_TOKENS_PER_CALL if provider_name == "GROQ" else None)

        delay = GROQ_DELAY if provider_name == "GROQ" else GEMINI_DELAY
        time.sleep(delay)

    if not daily_wall_hit:
        print(f"  [{provider_name}] {class_name} DONE - {saved_total} new examples", flush=True)


def run_provider(provider_name, provider_fn, output_path, model_name, classes, lock):
    daily_limit = DailyLimit(
        name=provider_name,
        max_rpd=GROQ_RPD_LIMIT if provider_name == "GROQ" else GEMINI_RPD_LIMIT,
        max_tpd=GROQ_TPD_LIMIT if provider_name == "GROQ" else None,
        tokens_per_call=GROQ_EST_TOKENS_PER_CALL if provider_name == "GROQ" else None,
    )

    print(f"\n{'='*50}", flush=True)
    print(f"  {provider_name} PROVIDER STARTING", flush=True)
    print(f"  Model: {model_name}", flush=True)
    print(f"  Classes: {classes}", flush=True)
    print(f"  Daily limits: {daily_limit.report()}", flush=True)
    print(f"  Output: {output_path}", flush=True)
    print(f"{'='*50}", flush=True)

    for cls in classes:
        generate_for_class(provider_fn, output_path, provider_name, model_name,
                           cls, SYNTHETIC_TARGETS[cls], daily_limit, lock)
        ok, reason = daily_limit.can_call()
        if not ok:
            print(f"\n  [{provider_name}] *** DAILY LIMIT REACHED: {reason} ***", flush=True)
            print(f"  [{provider_name}] Remaining classes will resume tomorrow.", flush=True)
            break

    print(f"\n{'='*50}", flush=True)
    print(f"  {provider_name} PROVIDER SESSION COMPLETE", flush=True)
    print(f"  Daily usage: {daily_limit.report()}", flush=True)
    final = count_existing(output_path)
    total = sum(final.values())
    for cls in sorted(SYNTHETIC_TARGETS.keys()) if provider_name == "GROQ" else sorted(GEMINI_CLASSES):
        t = SYNTHETIC_TARGETS[cls]
        done = "DONE" if final.get(cls, 0) >= t else "PENDING"
        print(f"    {cls:>15s}: {final.get(cls, 0):>4d} / {t:<4d}  [{done}]")
    print(f"    {'TOTAL':>15s}: {total}", flush=True)
    print(f"{'='*50}", flush=True)


# ── Print plan ──
print("=" * 60)
print("DUAL-PROVIDER GENERATION PLAN")
print("=" * 60)
print(f"\n  GROQ ({GROQ_MODEL}, {GROQ_DELAY}s delay):")
print(f"    Limits: {GROQ_TPD_LIMIT:,} TPD, {GROQ_RPD_LIMIT} RPD")
groq_total = 0
for cls in sorted(GROQ_CLASSES):
    t = SYNTHETIC_TARGETS[cls]
    calls = (t + BATCH_SIZE - 1) // BATCH_SIZE
    groq_total += t
    print(f"    {cls:>15s}: {t:>5d} synth → {calls:>3d} calls")
groq_calls = sum((SYNTHETIC_TARGETS[c] + BATCH_SIZE - 1) // BATCH_SIZE for c in GROQ_CLASSES)
groq_calls_per_day = GROQ_TPD_LIMIT // GROQ_EST_TOKENS_PER_CALL
groq_days = -(-groq_calls // groq_calls_per_day)  # ceil div
print(f"    {'TOTAL':>15s}: {groq_total:>5d} synth → {groq_calls:>3d} calls")
print(f"    Fits in 1 day? {'YES' if groq_calls <= groq_calls_per_day else f'NO → ~{groq_days} days ({groq_calls_per_day} calls/day)'}")

print(f"\n  GEMINI ({GEMINI_MODEL}, {GEMINI_DELAY}s delay):")
print(f"    Limits: {GEMINI_RPD_LIMIT} RPD")
gemini_total = 0
for cls in sorted(GEMINI_CLASSES):
    t = SYNTHETIC_TARGETS[cls]
    calls = (t + BATCH_SIZE - 1) // BATCH_SIZE
    gemini_total += t
    print(f"    {cls:>15s}: {t:>5d} synth → {calls:>3d} calls")
gemini_calls = sum((SYNTHETIC_TARGETS[c] + BATCH_SIZE - 1) // BATCH_SIZE for c in GEMINI_CLASSES)
gemini_days = -(-gemini_calls // GEMINI_RPD_LIMIT)
print(f"    {'TOTAL':>15s}: {gemini_total:>5d} synth → {gemini_calls:>3d} calls")
print(f"    Fits in 1 day? {'YES' if gemini_calls <= GEMINI_RPD_LIMIT else f'NO → ~{gemini_days} days ({GEMINI_RPD_LIMIT} calls/day)'}")

print(f"\n  Today's cap: Groq {min(groq_calls, groq_calls_per_day)} calls, "
      f"Gemini {min(gemini_calls, GEMINI_RPD_LIMIT)} calls")
print("=" * 60)

# ── Run in parallel ──
file_lock = threading.Lock()

groq_thread = threading.Thread(
    target=run_provider,
    args=("GROQ", call_groq, OUTPUT_GROQ, GROQ_MODEL, sorted(GROQ_CLASSES), file_lock),
    daemon=True,
)
gemini_thread = threading.Thread(
    target=run_provider,
    args=("GEMINI", call_gemini, OUTPUT_GEMINI, GEMINI_MODEL, sorted(GEMINI_CLASSES), file_lock),
    daemon=True,
)

print("\nStarting both providers in parallel...\n", flush=True)
groq_thread.start()
gemini_thread.start()

groq_thread.join()
gemini_thread.join()

# ── Final summary ──
print("\n" + "=" * 60)
print("DUAL-PROVIDER SESSION COMPLETE")
print("=" * 60)

groq_final = count_existing(OUTPUT_GROQ)
gemini_final = count_existing(OUTPUT_GEMINI)

print(f"\n  GROQ ({OUTPUT_GROQ}):")
for cls in sorted(GROQ_CLASSES):
    t = SYNTHETIC_TARGETS[cls]
    status = "DONE" if groq_final.get(cls, 0) >= t else "PENDING"
    print(f"    {cls:>15s}: {groq_final.get(cls, 0):>4d} / {t:<4d}  [{status}]")
print(f"    {'TOTAL':>15s}: {sum(groq_final.values())}")

print(f"\n  GEMINI ({OUTPUT_GEMINI}):")
for cls in sorted(GEMINI_CLASSES):
    t = SYNTHETIC_TARGETS[cls]
    status = "DONE" if gemini_final.get(cls, 0) >= t else "PENDING"
    print(f"    {cls:>15s}: {gemini_final.get(cls, 0):>4d} / {t:<4d}  [{status}]")
print(f"    {'TOTAL':>15s}: {sum(gemini_final.values())}")

combined = sum(groq_final.values()) + sum(gemini_final.values())
total_target = groq_total + gemini_total
print(f"\n  COMBINED: {combined} / {total_target}  ({combined/total_target*100:.1f}%)")
if combined < total_target:
    print(f"  Re-run this script tomorrow to continue (count_existing skips done classes).")
print("=" * 60)
