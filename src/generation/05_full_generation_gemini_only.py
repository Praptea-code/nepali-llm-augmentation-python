"""Full generation: Gemini-only, simple loop, 1000 examples per class."""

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

from src.config import get_gemini_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt.md")
TRAIN_PATH = os.path.join(PROJECT_ROOT, "data", "train_real.csv")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_gemini.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "full_generation_log.csv")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label_map = json.load(f)
ID_TO_LABEL = {int(k): v for k, v in label_map["ID_TO_LABEL"].items()}

import pandas as pd
df = pd.read_csv(TRAIN_PATH)
CLASSES = [ID_TO_LABEL[i] for i in sorted(int(x) for x in df["label"].unique())]
print(f"Classes ({len(CLASSES)}): {CLASSES}")

TARGET_PER_CLASS = 1000
BATCH_SIZE = 15
CALLS_PER_CLASS = (TARGET_PER_CLASS + BATCH_SIZE - 1) // BATCH_SIZE
DELAY_BETWEEN_CALLS = 3
MAX_RETRIES = 2
GEMINI_MODEL = "gemini-2.5-flash"

print(f"Target per class: {TARGET_PER_CLASS}")
print(f"Calls per class: {CALLS_PER_CLASS}")
print(f"Total API calls: {CALLS_PER_CLASS * len(CLASSES)}")
print()


def log_request(model, class_name, n_examples, success, error=""):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(), "gemini", model, class_name,
            n_examples, success, error,
        ])


def call_gemini(prompt):
    import requests
    api_key = get_gemini_key()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.9, "topP": 0.95, "maxOutputTokens": 4096},
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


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
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        return Counter(json.loads(l).get("class", "?") for l in f if l.strip())


existing = count_existing()
total_generated = 0
total_calls = 0

for class_name in CLASSES:
    already = existing.get(class_name, 0)
    if already >= TARGET_PER_CLASS:
        print(f"{class_name}: already has {already}, skipping.")
        continue

    calls_needed = (TARGET_PER_CLASS - already + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"\n{'='*50}")
    print(f"Generating for: {class_name} (have {already}, need {TARGET_PER_CLASS}, {calls_needed} calls)")
    print(f"{'='*50}")

    for call_idx in range(1, calls_needed + 1):
        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += f"\n\nGenerate exactly {BATCH_SIZE} examples as a JSON array."

        success = False
        error_msg = ""
        n_saved = 0

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = call_gemini(prompt)
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                print(f"  [{call_idx}/{calls_needed}] FAILED (attempt {attempt}): {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(DELAY_BETWEEN_CALLS * 2)

        if success:
            examples = extract_json_array(raw)
            with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
                for ex in examples:
                    if isinstance(ex, dict) and "text" in ex and "label" in ex:
                        ex["class"] = class_name
                        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        n_saved += 1
            print(f"  [{call_idx}/{calls_needed}] OK - saved {n_saved} examples")

        log_request(GEMINI_MODEL, class_name, n_saved, success, error_msg)
        total_generated += n_saved
        total_calls += 1

        if total_calls % 50 == 0:
            counts = count_existing()
            total_in_file = sum(counts.values())
            print(f"\n  --- PROGRESS: {total_calls} calls, {total_in_file} total examples in file ---\n")
            for c in CLASSES:
                print(f"    {c:>15s}: {counts.get(c, 0)}")
            print()

        time.sleep(DELAY_BETWEEN_CALLS)

print(f"\n{'='*50}")
print(f"GEMINI-ONLY GENERATION COMPLETE")
final = count_existing()
for cls in sorted(final.keys()):
    print(f"  {cls:>15s}: {final[cls]}")
print(f"  {'TOTAL':>15s}: {sum(final.values())}")
print(f"{'='*50}")
