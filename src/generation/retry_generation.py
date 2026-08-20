"""Retry generation for classes that were rate-limited."""

import csv
import json
import os
import re
import sys
import time
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.config import get_gemini_key, get_groq_key

PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt.md")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "pilot_gemini.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "pilot_generation_log.csv")

GEMINI_MODEL = "gemini-2.5-flash"

with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

# Classes needing more examples: (class_name, needed)
RETRY = [("Others", 20), ("Sports", 30), ("World", 30)]


def call_gemini(prompt: str) -> str:
    import requests
    api_key = get_gemini_key()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.9, "topP": 0.95, "maxOutputTokens": 4096},
    }
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"]


def extract_json_array(text: str) -> list:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return []


for class_name, needed in RETRY:
    print(f"\nRetrying {class_name} (need {needed} more)...")
    generated = 0
    attempt = 0

    while generated < needed:
        attempt += 1
        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += f"\n\nGenerate exactly 10 examples."

        try:
            print(f"  Attempt {attempt}: Calling Gemini...", end=" ", flush=True)
            raw = call_gemini(prompt)
            examples = extract_json_array(raw)
            n_saved = 0
            for ex in examples:
                if isinstance(ex, dict) and "text" in ex and "label" in ex:
                    ex["class"] = class_name
                    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
                        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n_saved += 1
            generated += n_saved
            print(f"OK ({n_saved} saved, total: {generated}/{needed})")
            with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().isoformat(), "gemini", GEMINI_MODEL, class_name, n_saved, True, ""])
        except Exception as e:
            print(f"FAILED ({e})")
            with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().isoformat(), "gemini", GEMINI_MODEL, class_name, 0, False, str(e)])

        time.sleep(5)

print("\nRetry complete!")
