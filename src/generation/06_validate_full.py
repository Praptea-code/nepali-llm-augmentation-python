"""Validate full generation output."""

import json
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COMBINED_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_combined.jsonl")

if not os.path.exists(COMBINED_PATH):
    print(f"ERROR: {COMBINED_PATH} not found. Run 05_full_generation.py first.")
    sys.exit(1)

class_counts = Counter()
total = 0
malformed = 0
empty_text = 0

with open(COMBINED_PATH, encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        total += 1
        try:
            ex = json.loads(line)
            cls = ex.get("class", "UNKNOWN")
            text = ex.get("text", "")
            if not text.strip():
                empty_text += 1
            class_counts[cls] += 1
        except json.JSONDecodeError:
            malformed += 1

MIN_PER_CLASS = 1400
print(f"=" * 50)
print(f"VALIDATION REPORT: raw_combined.jsonl")
print(f"=" * 50)
print(f"Total examples:   {total}")
print(f"Malformed lines:  {malformed}")
print(f"Empty text:       {empty_text}")
print(f"Unique classes:   {len(class_counts)}")
print()
print("Per-class distribution:")
all_ok = True
for cls in sorted(class_counts.keys()):
    count = class_counts[cls]
    status = "OK" if count >= MIN_PER_CLASS else "BELOW MIN"
    if count < MIN_PER_CLASS:
        all_ok = False
    print(f"  {cls:>15s}: {count:>6d}  [{status}]")
print()

if all_ok:
    print(f"PASS: All classes have >= {MIN_PER_CLASS} examples.")
else:
    print(f"FAIL: Some classes have < {MIN_PER_CLASS} examples.")

print(f"{'='*50}")
