"""01_load_and_split.py

Load the Nepali News Dataset.
- First, checks for locally downloaded Parquet files in the data/ folder.
- If not found, tries to download CSV from Hugging Face.
- Performs EDA, stratified split (70/15/15), and saves CSVs.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ── paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EDA_DIR = os.path.join(PROJECT_ROOT, "outputs", "eda")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ── 1. Check for Local Parquet Files (Option B) ──────────────────────────
train_local = os.path.join(DATA_DIR, "train-00000-of-00001.parquet")
val_local = os.path.join(DATA_DIR, "validation-00000-of-00001.parquet")
test_local = os.path.join(DATA_DIR, "test-00000-of-00001.parquet")

if os.path.exists(train_local) and os.path.exists(val_local) and os.path.exists(test_local):
    print(" Found local Parquet files. Loading them directly...")
    train_df = pd.read_parquet(train_local)
    val_df = pd.read_parquet(val_local)
    test_df = pd.read_parquet(test_local)
else:
    print(" Local Parquet files not found. Trying to download from Hugging Face...")
    # Fallback to loading via Hugging Face datasets library
    try:
        from datasets import load_dataset
        ds = load_dataset("caspro/Nepali_News_Dataset")
        train_df = ds["train"].to_pandas()
        val_df = ds["validation"].to_pandas()
        test_df = ds["test"].to_pandas()
        print(" Loaded successfully via Hugging Face datasets library.")
    except Exception as e:
        print(f" Failed to load: {e}")
        print("\nPlease download the Parquet files manually from:")
        print("  - https://huggingface.co/datasets/caspro/Nepali_News_Dataset/resolve/main/data/train-00000-of-00001.parquet")
        print("  - https://huggingface.co/datasets/caspro/Nepali_News_Dataset/resolve/main/data/validation-00000-of-00001.parquet")
        print("  - https://huggingface.co/datasets/caspro/Nepali_News_Dataset/resolve/main/data/test-00000-of-00001.parquet")
        print("\nSave them to your data/ folder and rerun this script.")
        raise

# ── 2. Combine for EDA ──────────────────────────────────────────────────────
df = pd.concat([train_df, val_df, test_df], ignore_index=True)
print(f"\nTotal dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ── 3. Standardize column names ────────────────────────────────────────────
# The dataset sometimes uses 'content' instead of 'text', or 'category' instead of 'label'
if 'text' not in df.columns and 'content' in df.columns:
    df.rename(columns={'content': 'text'}, inplace=True)
if 'label' not in df.columns and 'category' in df.columns:
    df.rename(columns={'category': 'label'}, inplace=True)

# If there is a 'title' and 'text', we combine them for better context
if 'title' in df.columns and 'text' in df.columns:
    print(" Combining 'title' and 'text' columns for better context.")
    df['text'] = df['title'] + " " + df['text']

print(f"Final columns: {list(df.columns)}")
print(f"Sample text: {df['text'].iloc[0][:100]}...")

# ── 4. EDA ─────────────────────────────────────────────────────────────────
unique_labels = sorted(df['label'].unique())
print(f"\nUnique labels: {unique_labels}")

# Map string labels to integers
LABEL_MAP = {name: idx for idx, name in enumerate(unique_labels)}
REVERSE_MAP = {idx: name for idx, name in enumerate(unique_labels)}
df["label"] = df["label"].map(LABEL_MAP)

print(f"\nLabel mapping: {REVERSE_MAP}")

# Class distribution
class_dist = df["label"].value_counts().sort_index().reset_index()
class_dist.columns = ["label", "count"]
class_dist["label_name"] = class_dist["label"].map(REVERSE_MAP)

print("\n-- Class Distribution --")
print(class_dist.to_string(index=False))
class_dist.to_csv(os.path.join(EDA_DIR, "class_distribution.csv"), index=False)

# Text length per class
df["text_length"] = df["text"].apply(lambda t: len(str(t).split()))
text_len_stats = (
    df.groupby("label")["text_length"]
    .agg(["mean", "median", "min", "max", "std"])
    .reset_index()
)
text_len_stats["label_name"] = text_len_stats["label"].map(REVERSE_MAP)

print("\n-- Text Length Stats (words) --")
print(text_len_stats.to_string(index=False))
text_len_stats.to_csv(os.path.join(EDA_DIR, "text_length_stats.csv"), index=False)

# Missing values & duplicates
n_missing = df[["text", "label"]].isnull().sum().sum()
n_duplicates = df.duplicated(subset=["text", "label"]).sum()

print(f"\nMissing values (text + label) : {n_missing}")
print(f"Exact duplicate rows          : {n_duplicates}")

df.drop(columns=["text_length"], inplace=True)

# ── 5. Stratified 70 / 15 / 15 split ──────────────────────────────────────
y = df["label"]

train_real, temp_real, y_train, y_temp = train_test_split(
    df, y, test_size=0.30, random_state=42, stratify=y
)

val_real, test_real, _, _ = train_test_split(
    temp_real, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# ── 6. Save CSVs ───────────────────────────────────────────────────────────
train_real.to_csv(os.path.join(DATA_DIR, "train_real.csv"), index=False)
val_real.to_csv(os.path.join(DATA_DIR, "validation_real.csv"), index=False)
test_real.to_csv(os.path.join(DATA_DIR, "test_real.csv"), index=False)

print(f"\n Saved -> data/train_real.csv      ({len(train_real)} rows)")
print(f" Saved -> data/validation_real.csv ({len(val_real)} rows)")
print(f" Saved -> data/test_real.csv       ({len(test_real)} rows)")

N = len(train_real)
print(f"\n N = {N}")