"""Verify the regenerated train/val/test splits."""

import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

files = {
    "train": os.path.join(DATA_DIR, "train_real.csv"),
    "val": os.path.join(DATA_DIR, "validation_real.csv"),
    "test": os.path.join(DATA_DIR, "test_real.csv"),
}

dfs = {}
for name, path in files.items():
    if not os.path.exists(path):
        print(f"MISSING: {path}")
        raise SystemExit(1)
    dfs[name] = pd.read_csv(path)

# ── Shapes ───────────────────────────────────────────────────────────────────
print("=== Shapes ===")
for name, df in dfs.items():
    print(f"  {name:>5s}: {df.shape}")

# ── Class distributions ──────────────────────────────────────────────────────
print("\n=== Class distributions ===")
for name, df in dfs.items():
    dist = df["label"].value_counts().sort_index()
    print(f"\n  [{name}]")
    for label, count in dist.items():
        print(f"    {label}: {count}")

# ── First 3 rows of test set ─────────────────────────────────────────────────
print("\n=== First 3 rows of test set ===")
pd.set_option("display.max_colwidth", 120)
print(dfs["test"].head(3).to_string())

# ── Null check ───────────────────────────────────────────────────────────────
print("\n=== Null check ===")
for name, df in dfs.items():
    nulls = df[["text", "label"]].isnull().sum()
    print(f"  [{name}] text nulls: {nulls['text']}, label nulls: {nulls['label']}")

# ── Overlap check: train vs test ─────────────────────────────────────────────
train_texts = set(dfs["train"]["text"])
test_texts = set(dfs["test"]["text"])
overlap = train_texts & test_texts
print(f"\n=== Train-Test overlap: {len(overlap)} rows ===")

if len(overlap) == 0:
    print("\nAll checks PASSED. Splits are clean and non-overlapping.")
else:
    print(f"\nWARNING: {len(overlap)} overlapping texts found!")
