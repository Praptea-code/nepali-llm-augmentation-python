"""Diagnose the current test_real.csv for corruption issues."""

import os
import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_PATH = os.path.join(PROJECT_ROOT, "data", "test_real.csv")

if not os.path.exists(TEST_PATH):
    print(f"File not found: {TEST_PATH}")
    raise SystemExit(1)

df = pd.read_csv(TEST_PATH)

print("=== Shape ===")
print(df.shape)

print("\n=== Column names ===")
print(df.columns.tolist())

print("\n=== Data types ===")
print(df.dtypes)

print("\n=== First 2 rows (full) ===")
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", None)
print(df.head(2).to_string())

print("\n=== Unique labels ===")
print(df["label"].unique())

newline_count = df["text"].astype(str).str.contains(r"\n", regex=False).sum()
print(f"\n=== Rows with newline in text: {newline_count} ===")
