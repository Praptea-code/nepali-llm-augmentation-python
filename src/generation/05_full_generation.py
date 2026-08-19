"""Full generation: 1500 synthetic examples per class using Gemini + Groq in parallel."""

import csv
import json
import os
import re
import sys
import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.config import get_gemini_key, get_groq_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt.md")
TRAIN_PATH = os.path.join(PROJECT_ROOT, "data", "train_real.csv")
OUTPUT_GEMINI = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_gemini.jsonl")
OUTPUT_GROQ = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_groq.jsonl")
OUTPUT_COMBINED = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_combined.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "full_generation_log.csv")

os.makedirs(os.path.dirname(OUTPUT_GEMINI), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

import pandas as pd

LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
with open(LABEL_MAP_PATH, encoding="utf-8") as f:
    label_map = json.load(f)
ID_TO_LABEL = {int(k): v for k, v in label_map["ID_TO_LABEL"].items()}

df = pd.read_csv(TRAIN_PATH)
unique_ids = sorted(int(x) for x in df["label"].unique())
CLASSES = [ID_TO_LABEL[i] for i in unique_ids]
print(f"Classes ({len(CLASSES)}): {CLASSES}")

TARGET_PER_CLASS = 1500
OVERGEN_FACTOR = 1.20
RAW_TARGET_PER_CLASS = int(TARGET_PER_CLASS * OVERGEN_FACTOR)
BATCH_SIZE = 10
CALLS_PER_CLASS = RAW_TARGET_PER_CLASS // BATCH_SIZE
CALLS_PER_CLASS_PER_PROVIDER = CALLS_PER_CLASS // 2
DELAY_BETWEEN_CALLS = 2
RETRY_DELAY = 10

GEMINI_MODEL = "gemini-3.6-flash"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK = "openai/gpt-oss-20b"

print(f"Target per class: {TARGET_PER_CLASS}")
print(f"Raw target per class (with buffer): {RAW_TARGET_PER_CLASS}")
print(f"Calls per class: {CALLS_PER_CLASS} ({CALLS_PER_CLASS_PER_PROVIDER} per provider)")
print(f"Total API calls: {CALLS_PER_CLASS * len(CLASSES)}")
print()

log_lock = threading.Lock()
print_lock = threading.Lock()
gemini_global_lock = threading.Lock()
groq_global_lock = threading.Lock()


def log_request(provider, model, class_name, n_examples, success, error=""):
    with log_lock:
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(), provider, model, class_name,
                n_examples, success, error,
            ])


def safe_print(msg):
    with print_lock:
        print(msg, flush=True)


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
                safe_print(f"      Rate limited on {model}, waiting {wait:.0f}s...")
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


def run_provider(provider_name, output_path):
    call_fn = call_gemini if provider_name == "gemini" else call_groq
    model_name = GEMINI_MODEL if provider_name == "gemini" else GROQ_MODEL
    global_lock = gemini_global_lock if provider_name == "gemini" else groq_global_lock

    total_saved = 0
    total_calls = 0

    for class_name in CLASSES:
        safe_print(f"\n[{provider_name.upper()}] Generating for: {class_name} ({CALLS_PER_CLASS_PER_PROVIDER} calls)")

        for call_idx in range(1, CALLS_PER_CLASS_PER_PROVIDER + 1):
            with global_lock:
                prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
                prompt += f"\n\nGenerate exactly {BATCH_SIZE} examples as a JSON array."

            success = False
            error_msg = ""
            n_saved = 0

            for attempt in range(3):
                try:
                    raw = call_fn(prompt)
                    success = True
                    break
                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "rate" in error_msg.lower():
                        safe_print(f"      Retrying in {RETRY_DELAY}s (attempt {attempt+1}/3)...")
                        time.sleep(RETRY_DELAY)
                    else:
                        break

            if success:
                examples = extract_json_array(raw)
                with open(output_path, "a", encoding="utf-8") as f:
                    for ex in examples:
                        if isinstance(ex, dict) and "text" in ex and "label" in ex:
                            ex["class"] = class_name
                            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                            n_saved += 1

            log_request(provider_name, model_name, class_name, n_saved, success, error_msg)
            total_saved += n_saved
            total_calls += 1

            if total_calls % 50 == 0:
                safe_print(f"  [{provider_name.upper()}] Progress: {total_calls} calls, {total_saved} examples saved")

            time.sleep(DELAY_BETWEEN_CALLS)

    safe_print(f"\n[{provider_name.upper()}] DONE: {total_saved} examples from {total_calls} calls")
    return total_saved


def merge_outputs():
    total = 0
    with open(OUTPUT_COMBINED, "w", encoding="utf-8") as out:
        for path in [OUTPUT_GEMINI, OUTPUT_GROQ]:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            out.write(line)
                            total += 1
    print(f"\nMerged {total} examples into {OUTPUT_COMBINED}")
    return total


if __name__ == "__main__":
    start = time.time()

    with ThreadPoolExecutor(max_workers=2) as executor:
        f_gemini = executor.submit(run_provider, "gemini", OUTPUT_GEMINI)
        f_groq = executor.submit(run_provider, "groq", OUTPUT_GROQ)
        f_gemini.result()
        f_groq.result()

    elapsed = time.time() - start
    merge_outputs()

    combined = Counter()
    for path in [OUTPUT_GEMINI, OUTPUT_GROQ]:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        cls = json.loads(line).get("class", "?")
                        combined[cls] += 1

    print(f"\n{'='*50}")
    print(f"FULL GENERATION COMPLETE ({elapsed/60:.1f} min)")
    for cls in sorted(combined.keys()):
        print(f"  {cls:>15s}: {combined[cls]}")
    print(f"  {'TOTAL':>15s}: {sum(combined.values())}")
    print(f"{'='*50}")
