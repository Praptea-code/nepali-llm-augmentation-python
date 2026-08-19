"""Validate the pilot generation output."""

import json
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "pilot_gemini.jsonl")

if not os.path.exists(OUTPUT_PATH):
    print(f"File not found: {OUTPUT_PATH}")
    sys.exit(1)

# ── Load all examples ────────────────────────────────────────────────────────
examples = []
errors = []
with open(OUTPUT_PATH, encoding="utf-8") as f:
    for line_num, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                errors.append(f"Line {line_num}: not a dict")
                continue
            if "text" not in obj:
                errors.append(f"Line {line_num}: missing 'text' key")
                continue
            if "label" not in obj:
                errors.append(f"Line {line_num}: missing 'label' key")
                continue
            examples.append(obj)
        except json.JSONDecodeError as e:
            errors.append(f"Line {line_num}: invalid JSON — {e}")

print(f"Total valid examples: {len(examples)}")
print(f"Parse errors: {len(errors)}")

# ── Count per class ──────────────────────────────────────────────────────────
class_counter = Counter(ex.get("class", ex.get("label", "unknown")) for ex in examples)
print(f"\nExamples per class:")
for cls, count in sorted(class_counter.items()):
    print(f"  {cls:>15s}: {count}")

# ── First 3 examples per class ──────────────────────────────────────────────
by_class = {}
for ex in examples:
    cls = ex.get("class", ex.get("label", "unknown"))
    by_class.setdefault(cls, []).append(ex)

print(f"\n{'='*60}")
print("FIRST 3 EXAMPLES PER CLASS")
print(f"{'='*60}")

for cls in sorted(by_class.keys()):
    print(f"\n--- {cls} ---")
    for i, ex in enumerate(by_class[cls][:3], 1):
        text = ex["text"]
        # Truncate for display
        display = text if len(text) <= 150 else text[:147] + "..."
        print(f"  {i}. {display}")

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"VALIDATION SUMMARY")
print(f"{'='*60}")
print(f"Total examples: {len(examples)}")
print(f"Unique classes: {len(class_counter)}")
print(f"Errors: {len(errors)}")

if errors:
    print(f"\nErrors:")
    for e in errors[:10]:
        print(f"  - {e}")
