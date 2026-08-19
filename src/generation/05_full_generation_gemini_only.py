"""Full generation: Groq-only, openai/gpt-oss-120b, 1000 examples per class."""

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
print("Classes ({}): {}".format(len(CLASSES), CLASSES))

TARGET_PER_CLASS = 1000
BATCH_SIZE = 15
CALLS_PER_CLASS = (TARGET_PER_CLASS + BATCH_SIZE - 1) // BATCH_SIZE
DELAY_BETWEEN_CALLS = 3
MAX_RETRIES = 2
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

print("Target per class:", TARGET_PER_CLASS)
print("Calls per class:", CALLS_PER_CLASS)
print("Total API calls:", CALLS_PER_CLASS * len(CLASSES))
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
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
        "max_tokens": 4096,
    }
    resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=120)
    if resp.status_code == 429:
        try:
            msg = resp.json().get("error", {}).get("message", "")
            m = re.search(r"retry in ([\d.]+)s", msg)
            wait = float(m.group(1)) + 2 if m else 15
        except Exception:
            wait = 15
        print("    Rate limited, waiting {:.0f}s...".format(wait), flush=True)
        time.sleep(wait)
        resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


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
        print("{}: already has {}, skipping.".format(class_name, already))
        continue

    calls_needed = (TARGET_PER_CLASS - already + BATCH_SIZE - 1) // BATCH_SIZE
    print("\n" + "=" * 50)
    print("Generating for: {} (have {}, need {}, {} calls)".format(
        class_name, already, TARGET_PER_CLASS, calls_needed))
    print("=" * 50)

    for call_idx in range(1, calls_needed + 1):
        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += "\n\nGenerate exactly {} examples as a JSON array.".format(BATCH_SIZE)

        success = False
        error_msg = ""
        n_saved = 0

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = call_groq(prompt)
                success = True
                break
            except Exception as e:
                error_msg = str(e)
                print("  [{}/{}] FAILED (attempt {}): {}".format(
                    call_idx, calls_needed, attempt, str(e)[:80]))
                if attempt < MAX_RETRIES:
                    time.sleep(DELAY_BETWEEN_CALLS * 2)

        if success:
            examples = extract_json_array(raw)
            with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
                for ex in examples:
                    if isinstance(ex, dict) and "text" in ex:
                        ex["label"] = class_name
                        ex["class"] = class_name
                        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        n_saved += 1
            print("  [{}/{}] OK - saved {} examples".format(
                call_idx, calls_needed, n_saved))

        log_request(GROQ_MODEL, class_name, n_saved, success, error_msg)
        total_generated += n_saved
        total_calls += 1

        if total_calls % 50 == 0:
            counts = count_existing()
            total_in_file = sum(counts.values())
            print("\n  --- PROGRESS: {} calls, {} total examples in file ---\n".format(
                total_calls, total_in_file))
            for c in CLASSES:
                print("    {:>15s}: {}".format(c, counts.get(c, 0)))
            print()

        time.sleep(DELAY_BETWEEN_CALLS)

print("\n" + "=" * 50)
print("GROQ-ONLY GENERATION COMPLETE")
final = count_existing()
for cls in sorted(final.keys()):
    print("  {:>15s}: {}".format(cls, final[cls]))
print("  {:>15s}: {}".format("TOTAL", sum(final.values())))
print("=" * 50)
