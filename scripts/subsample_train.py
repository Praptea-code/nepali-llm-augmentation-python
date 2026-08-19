"""
Subsample data/train_real.csv to exactly 5000 rows with minimum-floor
stratification: every class gets at least FLOOR examples (150), then
the remaining budget is distributed proportionally.

Excludes Blog (class 0, 21 examples) and Education (class 2, 132 examples)
— too few real examples for reliable generation or evaluation.
"""

import json
import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INPUT_PATH = os.path.join(PROJECT_ROOT, "data", "train_real.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_3k.csv")
MAPPING_PATH = os.path.join(PROJECT_ROOT, "data", "label_mapping.json")
TARGET_TOTAL = 3000
FLOOR = 100
EXCLUDED_LABELS = {0, 2}  # Blog (21 rows), Education (132 rows)

df = pd.read_csv(INPUT_PATH)
print(f"Original dataset: {len(df)} rows, {df['label'].nunique()} classes")

df = df[~df["label"].isin(EXCLUDED_LABELS)].copy()
print(f"After excluding classes {sorted(EXCLUDED_LABELS)}: {len(df)} rows, {df['label'].nunique()} classes")
print(f"Floor per class: {FLOOR}\n")

class_counts = df["label"].value_counts().sort_index()

# Step 1: guarantee FLOOR for each class (or all available if < FLOOR)
guaranteed = {}
for label, count in class_counts.items():
    guaranteed[label] = min(count, FLOOR)

guaranteed_total = sum(guaranteed.values())
remaining_budget = TARGET_TOTAL - guaranteed_total
print(f"Floor allocation: {guaranteed_total} ({len(guaranteed)} classes × {FLOOR})")
print(f"Remaining budget for proportional distribution: {remaining_budget}\n")

# Step 2: distribute remaining budget proportionally by real representation
# Only count real examples above the floor for proportion calculation
proportional_counts = {}
for label, count in class_counts.items():
    proportional_counts[label] = max(0, count - guaranteed[label])

total_proportional = sum(proportional_counts.values())
target_per_class = {}
for label in class_counts.index:
    if total_proportional > 0:
        share = proportional_counts[label] / total_proportional
    else:
        share = 1.0 / len(class_counts)
    target_per_class[label] = guaranteed[label] + round(remaining_budget * share)

# Step 3: fix rounding to hit exactly TARGET_TOTAL
diff = TARGET_TOTAL - sum(target_per_class.values())
if diff != 0:
    remainders = {}
    for label in class_counts.index:
        if total_proportional > 0:
            share = proportional_counts[label] / total_proportional
        else:
            share = 1.0 / len(class_counts)
        exact = guaranteed[label] + remaining_budget * share
        remainders[label] = exact - target_per_class[label]
    if diff > 0:
        for idx in pd.Series(remainders).sort_values(ascending=False).index[:diff]:
            target_per_class[idx] += 1
    else:
        for idx in pd.Series(remainders).sort_values().index[:abs(diff)]:
            target_per_class[idx] -= 1

# Step 4: clamp to available and warn
for label in class_counts.index:
    if target_per_class[label] > class_counts[label]:
        print(f"  WARNING: class {label} target {target_per_class[label]} > "
              f"available {class_counts[label]}, clamping")
        target_per_class[label] = class_counts[label]

# Step 5: sample
samples = []
for label, n in target_per_class.items():
    class_df = df[df["label"] == label]
    sampled = class_df.sample(n=n, random_state=42)
    samples.append(sampled)

result = pd.concat(samples).sample(frac=1, random_state=42).reset_index(drop=True)

# Renumber labels to 0..7 to match the updated label_mapping.json
old_labels = sorted(result["label"].unique())
remap = {old: new for new, old in enumerate(old_labels)}
result["label"] = result["label"].map(remap)

result.to_csv(OUTPUT_PATH, index=False)

# Load mapping for name display
with open(MAPPING_PATH) as f:
    lm = json.load(f)
id_to_label = {int(k): v for k, v in lm["ID_TO_LABEL"].items()}

print(f"\nSubsampled dataset: {len(result)} rows saved to {OUTPUT_PATH}")
print(f"Labels renumbered {sorted(remap.values())} to match updated label_mapping.json\n")

print("Per-class breakdown:")
print(f"  {'ID':>4s}  {'Class':>15s}  {'Real':>6s}  {'Sampled':>8s}  {'Pct':>6s}")
print(f"  {'-'*4}  {'-'*15}  {'-'*6}  {'-'*8}  {'-'*6}")
for label in sorted(result["label"].unique()):
    n = (result["label"] == label).sum()
    name = id_to_label.get(label, "?")
    orig_label = old_labels[label]
    real_count = class_counts[orig_label]
    print(f"  {label:>4d}  {name:>15s}  {real_count:>6d}  {n:>8d}  {n/len(result)*100:>5.1f}%")
print(f"  {'-'*4}  {'-'*15}  {'-'*6}  {'-'*8}  {'-'*6}")
print(f"  {'':>4s}  {'TOTAL':>15s}  {int(class_counts.sum()):>6d}  {len(result):>8d}  100.0%")
