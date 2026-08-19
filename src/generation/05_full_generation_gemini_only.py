"""
Full generation: Groq-only (openai/gpt-oss-120b), per-class synthetic
targets based on 50% of each class's real count in train_real_5k.csv.

Excludes Blog and Education (too few real examples).
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.config import get_groq_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt_short.md")
TRAIN_5K_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_5k.csv")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_groq.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "full_generation_log.csv")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8"):
    pass

with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

with open(LABEL_MAP_PATH) as f:
    label_map = json.load(f)
ID_TO_LABEL = {int(k): v for k, v in label_map["ID_TO_LABEL"].items()}

import pandas as pd
df = pd.read_csv(TRAIN_5K_PATH)
real_counts = df["label"].value_counts().sort_index()

# Per-class synthetic targets: 50% of real count
SYNTHETIC_TARGETS = {}
for label_id, real_n in real_counts.items():
    class_name = ID_TO_LABEL[label_id]
    SYNTHETIC_TARGETS[class_name] = max(1, real_n // 2)

CLASSES = [ID_TO_LABEL[i] for i in sorted(int(x) for x in df["label"].unique()))

BATCH_SIZE = 15
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK = "openai/gpt-oss-20b"
RETRY_DELAY = 10

print("=" * 60)
print("PER-CLASS SYNTHETIC TARGETS (50% of real count)")
print("=" * 60)
total_target = 0
for cls in CLASSES:
    target = SYNTHETIC_TARGETS[cls]
    real_n = real_counts[[k for k, v in ID_TO_LABEL.items() if v == cls][0]]
    calls = (target + BATCH_SIZE - 1) // BATCH_SIZE
    total_target += target
    print(f"  {cls:>15s}:  real={real_n:>5d}  →  synth_target={target:>5d}  ({calls} calls)")
print(f"  {'':>15s}   {'':>5s}     {'':>1s}{'TOTAL':>14s}={total_target:>5d}")
print("=" * 60)
print()

parser = argparse.ArgumentParser()
parser.add_argument("--limit-per-class", type=int, default=None,
                    help="Override: cap synthetic examples per class")
args = parser.parse_args()
if args.limit_per_class is not None:
    for cls in CLASSES:
        SYNTHETIC_TARGETS[cls] = min(SYNTHETIC_TARGETS[cls], args.limit_per_class)
    total_target = sum(SYNTHETIC_TARGETS.values())
    print(f"  --limit-per-class override: {args.limit_per_class}")
    print(f"  New total target: {total_target}\n")

total_calls = sum((v + BATCH_SIZE - 1) // BATCH_SIZE for v in SYNTHETIC_TARGETS.values())
print(f"Total API calls needed: {total_calls}")
print()


def log_request(model, class_name, n_examples, success, error=""):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(), "groq", model, class_name,
            n_examples, success, error,
        ])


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


existing = count_existing()
total_generated = 0
api_calls_made = 0
sanity_check_done = False

for class_name in CLASSES:
    target = SYNTHETIC_TARGETS[class_name]
    already = existing.get(class_name, 0)
    if already >= target:
        print(f"{class_name}: already has {already}, skipping.")
        continue

    calls_needed = (target - already + BATCH_SIZE - 1) // BATCH_SIZE
    print("\n" + "=" * 50)
    print(f"Generating for: {class_name} (have {already}, need {target}, {calls_needed} calls)")
    print("=" * 50)

    for call_idx in range(1, calls_needed + 1):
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
                print(f"  [{call_idx}/{calls_needed}] FAILED (attempt {attempt}): {str(e)[:80]}")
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

            if not sanity_check_done and n_saved > 0:
                print(f"\n  --- SANITY CHECK (first batch of {class_name}) ---")
                for i, ex in enumerate(examples):
                    if isinstance(ex, dict) and "text" in ex:
                        print(f"    [{i+1}] label={ex.get('label')}  class={ex.get('class')}")
                print("  --- END SANITY CHECK ---\n")
                sanity_check_done = True

            print(f"  [{call_idx}/{calls_needed}] OK - saved {n_saved} examples")

        log_request(GROQ_MODEL, class_name, n_saved, success, error_msg)
        total_generated += n_saved
        api_calls_made += 1

        if api_calls_made % 50 == 0:
            counts = count_existing()
            total_in_file = sum(counts.values())
            print(f"\n  --- PROGRESS: {api_calls_made} calls, {total_in_file} total examples in file ---\n")
            for c in CLASSES:
                print(f"    {c:>15s}: {counts.get(c, 0)} / {SYNTHETIC_TARGETS[c]}")
            print()

        time.sleep(60)  # 8K TPM limit; ~7.3K tokens/call → max 1 call/min

print("\n" + "=" * 50)
print("GROQ GENERATION COMPLETE")
final = count_existing()
for cls in CLASSES:
    print(f"  {cls:>15s}: {final.get(cls, 0)} / {SYNTHETIC_TARGETS[cls]}")
print(f"  {'TOTAL':>15s}: {sum(final.values())} / {total_target}")
print("=" * 50)
