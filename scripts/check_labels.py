"""Quick audit of data/synthetic/raw_gemini.jsonl: counts per label, malformed lines."""

import json
import os
import sys
from collections import Counter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FILE = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_gemini.jsonl")

if not os.path.exists(FILE):
    print("File not found:", FILE)
    sys.exit(1)

label_counts = Counter()
malformed = 0
total_lines = 0

with open(FILE, encoding="utf-8") as f:
    for line in f:
        total_lines += 1
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        label_counts[rec.get("label", rec.get("class", "?"))] += 1

print("Total lines in file:", total_lines)
print("Successfully parsed:", sum(label_counts.values()))
if malformed:
    print("Malformed / skipped:", malformed)
print()
print("Per-label breakdown:")
for label in sorted(label_counts):
    print("  {:>30s}: {}".format(label, label_counts[label]))
print("  {:>30s}: {}".format("TOTAL", sum(label_counts.values())))
