"""Pilot generation: 30 examples per class using Groq (fallback to Gemini)."""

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

from src.config import get_gemini_key, get_groq_key

# ── Paths ────────────────────────────────────────────────────────────────────
PROMPT_PATH = os.path.join(PROJECT_ROOT, "prompts", "generation_prompt.md")
TRAIN_PATH = os.path.join(PROJECT_ROOT, "data", "train_real.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "pilot_gemini.jsonl")
LOG_PATH = os.path.join(PROJECT_ROOT, "logs", "pilot_generation_log.csv")

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

# ── Load prompt template ─────────────────────────────────────────────────────
with open(PROMPT_PATH, encoding="utf-8") as f:
    PROMPT_TEMPLATE = f.read()

# ── Load classes from train_real.csv ─────────────────────────────────────────
import pandas as pd

df = pd.read_csv(TRAIN_PATH)
ID_TO_LABEL = {
    0: "Blog", 1: "Diaspora", 2: "Education", 3: "Entertainment",
    4: "Feature", 5: "News", 6: "Opinion", 7: "Others",
    8: "Sports", 9: "World",
}
CLASSES = [ID_TO_LABEL[i] for i in sorted(ID_TO_LABEL.keys())]
print(f"Classes ({len(CLASSES)}): {CLASSES}")

# ── API helpers ──────────────────────────────────────────────────────────────
EXAMPLES_PER_CALL = 10
CALLS_PER_CLASS = 3
TARGET_PER_CLASS = 30
DELAY_BETWEEN_CALLS = 10

GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACK = "openai/gpt-oss-20b"


def call_gemini(prompt: str) -> str:
    """Call Gemini via REST API."""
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


def call_groq(prompt: str) -> str:
    """Call Groq via REST API, trying primary then fallback model."""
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
        resp = requests.post(url, json=payload, headers=headers, timeout=120)
        if resp.status_code == 429:
            # Parse retry-after from error message
            try:
                body = resp.json()
                msg = body.get("error", {}).get("message", "")
                import re as _re
                m = _re.search(r"retry in ([\d.]+)s", msg)
                if m:
                    wait = float(m.group(1)) + 2
                    print(f"    Rate limited, waiting {wait:.0f}s...", end=" ", flush=True)
                    time.sleep(wait)
                    # Retry same model
                    resp = requests.post(url, json=payload, headers=headers, timeout=120)
            except Exception:
                pass
        if resp.ok:
            return resp.json()["choices"][0]["message"]["content"]
        # If 413 (too large) or other error, try next model
        if resp.status_code == 413:
            continue
        resp.raise_for_status()
    raise Exception(f"Groq failed on all models")


def extract_json_array(text: str) -> list:
    """Extract JSON array from LLM response, tolerating markdown fences and thinking tags."""
    text = text.strip()
    # Strip <thinking>...</thinking> blocks from reasoning models
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return []


def log_request(provider: str, model: str, class_name: str,
                n_examples: int, success: bool, error: str = ""):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(), provider, model, class_name,
            n_examples, success, error,
        ])


def count_existing() -> Counter:
    if not os.path.exists(OUTPUT_PATH):
        return Counter()
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        return Counter(json.loads(l).get("class", "?") for l in f if l.strip())


# ── Main generation loop ─────────────────────────────────────────────────────
existing = count_existing()
total_generated = 0

for class_name in CLASSES:
    already = existing.get(class_name, 0)
    if already >= TARGET_PER_CLASS:
        print(f"\n{class_name}: already has {already} examples, skipping.")
        continue

    calls_needed = (TARGET_PER_CLASS - already + EXAMPLES_PER_CALL - 1) // EXAMPLES_PER_CALL
    calls_needed = min(calls_needed, CALLS_PER_CLASS)
    print(f"\n{'='*50}")
    print(f"Generating for: {class_name} (have {already}, need {TARGET_PER_CLASS})")
    print(f"{'='*50}")

    for call_idx in range(1, calls_needed + 1):
        prompt = PROMPT_TEMPLATE.replace("[TARGET_CLASS]", class_name)
        prompt += f"\n\nGenerate exactly {EXAMPLES_PER_CALL} examples as a JSON array."

        provider, model, raw, success, error_msg = "", "", "", False, ""

        # Try Groq first (works with full prompt)
        try:
            print(f"  [{call_idx}/{calls_needed}] Calling Groq ({GROQ_MODEL})...", end=" ", flush=True)
            raw = call_groq(prompt)
            provider, model = "groq", GROQ_MODEL
            success = True
            print("OK")
        except Exception as e:
            error_msg = f"Groq: {e}"
            print(f"FAILED ({e})")
            # Fallback to Gemini
            try:
                print(f"  [{call_idx}/{calls_needed}] Falling back to Gemini...", end=" ", flush=True)
                raw = call_gemini(prompt)
                provider, model = "gemini", GEMINI_MODEL
                success = True
                error_msg = ""
                print("OK")
            except Exception as e2:
                error_msg += f" | Gemini: {e2}"
                print(f"FAILED ({e2})")

        examples = extract_json_array(raw) if success else []
        n_saved = 0
        for ex in examples:
            if isinstance(ex, dict) and "text" in ex and "label" in ex:
                ex["class"] = class_name
                with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                n_saved += 1

        log_request(provider, model, class_name, n_saved, success, error_msg)
        total_generated += n_saved
        print(f"  Saved {n_saved} examples (session total: {total_generated})")

        if call_idx < calls_needed:
            time.sleep(DELAY_BETWEEN_CALLS)

print(f"\n{'='*50}")
print(f"PILOT GENERATION COMPLETE")
print(f"Session generated: {total_generated}")

final = count_existing()
for cls in sorted(final.keys()):
    print(f"  {cls:>15s}: {final[cls]}")
print(f"  {'TOTAL':>15s}: {sum(final.values())}")
print(f"{'='*50}")
