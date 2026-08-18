"""Regenerate clean train/val/test splits from Parquet source files."""

import json
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ── 1. Load parquet files ────────────────────────────────────────────────────
print("Loading Parquet files...")
train_raw = pd.read_parquet(os.path.join(DATA_DIR, "train-00000-of-00001.parquet"))
val_raw = pd.read_parquet(os.path.join(DATA_DIR, "validation-00000-of-00001.parquet"))
test_raw = pd.read_parquet(os.path.join(DATA_DIR, "test-00000-of-00001.parquet"))

print(f"  train: {train_raw.shape}  val: {val_raw.shape}  test: {test_raw.shape}")

# ── 2. Combine for consistent processing ─────────────────────────────────────
df = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)
print(f"\nCombined shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ── 3. Standardize column names ──────────────────────────────────────────────
if "text" not in df.columns and "content" in df.columns:
    df.rename(columns={"content": "text"}, inplace=True)
    print("Renamed 'content' -> 'text'")
if "label" not in df.columns and "category" in df.columns:
    df.rename(columns={"category": "label"}, inplace=True)
    print("Renamed 'category' -> 'label'")

# Drop unnecessary columns
drop_cols = [c for c in df.columns if c not in ("text", "label")]
df.drop(columns=drop_cols, inplace=True, errors="ignore")
print(f"Kept columns: {list(df.columns)}")

# ── 4. Map string labels to integers ─────────────────────────────────────────
unique_labels = sorted(df["label"].unique())
print(f"\nUnique labels ({len(unique_labels)}): {unique_labels}")

# Check if labels are already numeric
if pd.api.types.is_numeric_dtype(df["label"]):
    ID_TO_LABEL = {int(v): int(v) for v in unique_labels}
    LABEL_TO_ID = {v: v for v in ID_TO_LABEL}
    print(f"Labels already integer. Mapping: {ID_TO_LABEL}")
else:
    LABEL_TO_ID = {label: idx for idx, label in enumerate(unique_labels)}
    ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
    df["label"] = df["label"].map(LABEL_TO_ID)
    print(f"Label mapping: {ID_TO_LABEL}")

# ── 5. Clean text column ─────────────────────────────────────────────────────
print("\nCleaning text...")
df["text"] = df["text"].astype(str)
df["text"] = df["text"].str.replace(r"[\n\r]+", " ", regex=True)
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)
df["text"] = df["text"].str.strip()

# ── 6. Drop duplicates and nulls ─────────────────────────────────────────────
before = len(df)
df.dropna(subset=["text", "label"], inplace=True)
df.drop_duplicates(subset=["text"], inplace=True)
print(f"Dropped {before - len(df)} rows (nulls + duplicates). Clean size: {len(df)}")

# ── 7. Stratified 70/15/15 split ─────────────────────────────────────────────
y = df["label"]

train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, stratify=y
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"]
)

print(f"\nSplit sizes:")
print(f"  train: {len(train_df)}")
print(f"  val:   {len(val_df)}")
print(f"  test:  {len(test_df)}")

# ── 8. Save CSVs ─────────────────────────────────────────────────────────────
train_df.to_csv(os.path.join(DATA_DIR, "train_real.csv"), index=False)
val_df.to_csv(os.path.join(DATA_DIR, "validation_real.csv"), index=False)
test_df.to_csv(os.path.join(DATA_DIR, "test_real.csv"), index=False)
print("\nSaved train_real.csv, validation_real.csv, test_real.csv")

# ── 9. Save label mapping ────────────────────────────────────────────────────
mapping_path = os.path.join(DATA_DIR, "label_mapping.json")
with open(mapping_path, "w", encoding="utf-8") as f:
    json.dump({"LABEL_TO_ID": LABEL_TO_ID, "ID_TO_LABEL": {str(k): v for k, v in ID_TO_LABEL.items()}}, f, ensure_ascii=False, indent=2)
print(f"Saved label_mapping.json")

# ── 10. Final output ─────────────────────────────────────────────────────────
N = len(train_df)
print(f"\nN = {N}")
