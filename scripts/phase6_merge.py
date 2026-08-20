"""
Phase 6: Merge real + filtered synthetic into training CSVs.

Outputs:
  data/train_0pct.csv   — real only (control, ~3000 rows)
  data/train_50pct.csv  — real + synthetic at 50% augmentation
  data/train_25pct.csv  — real + synthetic at 25% augmentation (half of 50%)
"""

import json
import os
import random
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REAL_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_3k.csv")
SYNTH_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "filtered_groq.jsonl")

TARGETS_50 = {
    "Diaspora": 60,
    "Entertainment": 83,
    "Feature": 80,
    "News": 613,
    "Opinion": 86,
    "Others": 166,
    "Sports": 355,
    "World": 55,
}

with open(os.path.join(PROJECT_ROOT, "data", "label_mapping.json")) as f:
    lm = json.load(f)
ID_TO_LABEL = {int(k): v for k, v in lm["ID_TO_LABEL"].items()}
LABEL_TO_ID = {v: int(k) for k, v in lm["ID_TO_LABEL"].items()}

# ── Load real data ──
real_df = pd.read_csv(REAL_PATH)

# ── Load filtered synthetic ──
syn_records = []
with open(SYNTH_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            syn_records.append(json.loads(line))

syn_df = pd.DataFrame(syn_records)

print("=" * 60)
print("PHASE 6: MERGE REAL + SYNTHETIC")
print("=" * 60)
print(f"  Real (train_real_3k):   {len(real_df)} rows")
print(f"  Synthetic (filtered):   {len(syn_df)} rows available")
print()

# ── train_0pct.csv: real only ──
out_0pct = os.path.join(PROJECT_ROOT, "data", "train_0pct.csv")
real_df[["text", "label"]].to_csv(out_0pct, index=False)

print(f"  train_0pct.csv: {len(real_df)} rows (real only)")
print()

# ── Trim synthetic to exact 50% targets ──
def trim_synthetic(syn_df, targets, seed=42):
    trimmed = []
    for cls, target in targets.items():
        pool = syn_df[syn_df["label"] == cls]
        if len(pool) > target:
            pool = pool.sample(n=target, random_state=seed)
        trimmed.append(pool)
    return pd.concat(trimmed).reset_index(drop=True)

syn_50 = trim_synthetic(syn_df, TARGETS_50)
syn_50["label"] = syn_50["label"].map(LABEL_TO_ID)

# ── train_50pct.csv: real + 50% synthetic ──
train_50 = pd.concat([real_df[["text", "label"]], syn_50[["text", "label"]]])
train_50 = train_50.sample(frac=1, random_state=42).reset_index(drop=True)
out_50pct = os.path.join(PROJECT_ROOT, "data", "train_50pct.csv")
train_50.to_csv(out_50pct, index=False)

# ── train_25pct.csv: real + half of 50% targets ──
TARGETS_25 = {k: max(1, v // 2) for k, v in TARGETS_50.items()}
syn_25 = trim_synthetic(syn_df, TARGETS_25)
syn_25["label"] = syn_25["label"].map(LABEL_TO_ID)

train_25 = pd.concat([real_df[["text", "label"]], syn_25[["text", "label"]]])
train_25 = train_25.sample(frac=1, random_state=42).reset_index(drop=True)
out_25pct = os.path.join(PROJECT_ROOT, "data", "train_25pct.csv")
train_25.to_csv(out_25pct, index=False)

# ── Print breakdowns ──
files = [
    ("train_0pct.csv (real only)", real_df),
    ("train_50pct.csv (real + 50% synth)", train_50),
    ("train_25pct.csv (real + 25% synth)", train_25),
]

for name, df in files:
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Total rows: {len(df)}")
    print()
    print(f"  {'ID':>4s}  {'Class':>15s}  {'Count':>6s}")
    print(f"  {'-'*4}  {'-'*15}  {'-'*6}")
    for label_id in sorted(df["label"].unique()):
        n = (df["label"] == label_id).sum()
        cls_name = ID_TO_LABEL.get(label_id, f"?{label_id}")
        print(f"  {label_id:>4d}  {cls_name:>15s}  {n:>6d}")
    print(f"  {'-'*4}  {'-'*15}  {'-'*6}")
    print(f"  {'':>4s}  {'TOTAL':>15s}  {len(df):>6d}")

print()
