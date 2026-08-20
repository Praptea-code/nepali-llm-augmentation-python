"""Filter validation/test to 8 classes, renumber labels to 0-7."""

import json
import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXCLUDED = {0, 2}
REMAP = {1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7}

with open(os.path.join(PROJECT_ROOT, "data", "label_mapping.json")) as f:
    lm = json.load(f)
id_to_label = {int(k): v for k, v in lm["ID_TO_LABEL"].items()}

for name in ["validation_real", "test_real"]:
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", f"{name}.csv"))
    before = len(df)
    df = df[~df["label"].isin(EXCLUDED)].copy()
    df["label"] = df["label"].map(REMAP)
    out = os.path.join(PROJECT_ROOT, "data", f"{name}_8class.csv")
    df.to_csv(out, index=False)

    print(f"{name}.csv: {before} -> {len(df)} rows (removed {before - len(df)})")
    print(f"Saved to {out}\n")

    print(f"  {'ID':>4s}  {'Class':>15s}  {'Count':>6s}")
    print(f"  {'-'*4}  {'-'*15}  {'-'*6}")
    for label_id in sorted(df["label"].unique()):
        n = (df["label"] == label_id).sum()
        print(f"  {label_id:>4d}  {id_to_label[label_id]:>15s}  {n:>6d}")
    print(f"  {'-'*4}  {'-'*15}  {'-'*6}")
    print(f"  {'':>4s}  {'TOTAL':>15s}  {len(df):>6d}\n")
