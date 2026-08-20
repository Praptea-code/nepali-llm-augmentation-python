"""
Phase 5: Quality filtering for data/synthetic/raw_groq.jsonl

Checks applied (in order):
  1. Script check    — reject if <60% Devanagari characters
  2. Exact dedup     — remove duplicate texts
  3. Near-dedup      — sentence-embedding cosine similarity >0.95 threshold
  4. Real-data cross — reject near-copies of train_real_3k.csv (same threshold)

Output: data/synthetic/filtered_groq.jsonl
"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "raw_groq.jsonl")
REAL_PATH = os.path.join(PROJECT_ROOT, "data", "train_real_3k.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic", "filtered_groq.jsonl")

DEVANAGARI_RANGE = (0x0900, 0x097F)
MIN_DEVANAGARI_RATIO = 0.60
SIMILARITY_THRESHOLD = 0.95


def is_devanagari(ch):
    cp = ord(ch)
    return DEVANAGARI_RANGE[0] <= cp <= DEVANAGARI_RANGE[1]


def devanagari_ratio(text):
    if not text:
        return 0.0
    alpha = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not alpha:
        return 0.0
    return sum(1 for ch in alpha if is_devanagari(ch)) / len(alpha)


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def load_real_csv(path):
    import pandas as pd
    df = pd.read_csv(path)
    return df["text"].tolist()


def build_embeddings(texts, batch_size=64):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = model.encode(texts, batch_size=batch_size,
                              show_progress_bar=True, normalize_embeddings=True)
    return np.array(embeddings)


def cosine_sim_matrix(a, b):
    return a @ b.T


def find_near_dups(query_embs, ref_embs, threshold):
    """Return set of indices into query_embs that are near-duplicates of any ref."""
    dups = set()
    batch = 512
    for i in range(0, len(query_embs), batch):
        sims = query_embs[i:i+batch] @ ref_embs.T
        hits = np.where(sims >= threshold)
        for row, col in zip(hits[0], hits[1]):
            dups.add(i + row)
    return dups


# ── Load data ──
print("Loading data...")
records = load_jsonl(RAW_PATH)
real_texts = load_real_csv(REAL_PATH)
print(f"  Synthetic: {len(records)} examples")
print(f"  Real (train_3k): {len(real_texts)} texts\n")

labels = [r.get("label", "?") for r in records]
label_set = sorted(set(labels))

# ── Check 1: Script check ──
print("=" * 60)
print("CHECK 1: Devanagari script ratio")
print("=" * 60)
script_pass = []
script_fail = []
for i, rec in enumerate(records):
    text = rec.get("text", "")
    ratio = devanagari_ratio(text)
    if ratio >= MIN_DEVANAGARI_RATIO:
        script_pass.append(i)
    else:
        script_fail.append((i, ratio, text[:60]))

fail_by_label = Counter()
for i, ratio, _ in script_fail:
    fail_by_label[labels[i]] += 1
print(f"  Pass: {len(script_pass)}  |  Fail: {len(script_fail)}")
for lbl in label_set:
    total = labels.count(lbl)
    fails = fail_by_label.get(lbl, 0)
    print(f"    {lbl:>15s}: {total:>4d} in, {fails:>3d} script-fail")
print()

# ── Check 2: Exact dedup ──
print("=" * 60)
print("CHECK 2: Exact deduplication")
print("=" * 60)
seen_texts = set()
exact_pass = []
exact_fail = []
for i in script_pass:
    text = records[i].get("text", "").strip()
    if text in seen_texts:
        exact_fail.append(i)
    else:
        seen_texts.add(text)
        exact_pass.append(i)

fail_by_label = Counter()
for i in exact_fail:
    fail_by_label[labels[i]] += 1
print(f"  Pass: {len(exact_pass)}  |  Fail: {len(exact_fail)} (exact dups)")
for lbl in label_set:
    total = len([i for i in script_pass if labels[i] == lbl])
    fails = fail_by_label.get(lbl, 0)
    print(f"    {lbl:>15s}: {total:>4d} in, {fails:>3d} exact-dup")
print()

# ── Check 3 + 4: Embedding-based near-dedup ──
print("=" * 60)
print("CHECK 3+4: Near-duplicate detection (sentence embeddings)")
print("=" * 60)
print(f"  Threshold: cosine similarity > {SIMILARITY_THRESHOLD}")
print(f"  Building embeddings for {len(exact_pass)} synthetic + {len(real_texts)} real texts...")

syn_texts = [records[i].get("text", "") for i in exact_pass]
all_texts = syn_texts + real_texts
all_embs = build_embeddings(all_texts)
syn_embs = all_embs[:len(syn_texts)]
real_embs = all_embs[len(syn_texts):]

# Within-synthetic near-dups (upper triangle)
print("  Checking within-synthetic near-duplicates...")
within_dups = set()
batch = 512
for i in range(0, len(syn_embs), batch):
    sims = syn_embs[i:i+batch] @ syn_embs.T
    for row in range(sims.shape[0]):
        for col in range(i + row + 1, sims.shape[1]):
            if sims[row, col] >= SIMILARITY_THRESHOLD:
                within_dups.add(i + row)
                within_dups.add(col)

# Against real data
print("  Checking against real training data...")
real_dups = find_near_dups(syn_embs, real_embs, SIMILARITY_THRESHOLD)

near_pass = []
near_fail_within = []
near_fail_real = []
for pos, i in enumerate(exact_pass):
    if pos in within_dups:
        near_fail_within.append(i)
    elif pos in real_dups:
        near_fail_real.append(i)
    else:
        near_pass.append(i)

fail_within_by_label = Counter()
fail_real_by_label = Counter()
for i in near_fail_within:
    fail_within_by_label[labels[i]] += 1
for i in near_fail_real:
    fail_real_by_label[labels[i]] += 1

print(f"  Pass: {len(near_pass)}  |  Fail: {len(near_fail_within)} (within-dup) + {len(near_fail_real)} (real-dup)")
for lbl in label_set:
    total = len([i for i in exact_pass if labels[i] == lbl])
    fw = fail_within_by_label.get(lbl, 0)
    fr = fail_real_by_label.get(lbl, 0)
    print(f"    {lbl:>15s}: {total:>4d} in, {fw:>3d} within-dup, {fr:>3d} real-dup")
print()

# ── Write output ──
filtered = [records[i] for i in near_pass]
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    for rec in filtered:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# ── Final summary ──
print("=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"  Input:     {len(records)}")
print(f"  Output:    {len(filtered)}")
print(f"  Rejected:  {len(records) - len(filtered)}")
print()

print("  Per-class pass rates:")
print(f"  {'Class':>15s}  {'In':>5s}  {'Out':>5s}  {'Pass%':>6s}")
print(f"  {'-'*15}  {'-'*5}  {'-'*5}  {'-'*6}")
for lbl in label_set:
    in_count = labels.count(lbl)
    out_count = sum(1 for r in filtered if r.get("label") == lbl)
    pct = out_count / in_count * 100 if in_count else 0
    print(f"  {lbl:>15s}  {in_count:>5d}  {out_count:>5d}  {pct:>5.1f}%")
print(f"  {'-'*15}  {'-'*5}  {'-'*5}  {'-'*6}")
print(f"  {'TOTAL':>15s}  {len(records):>5d}  {len(filtered):>5d}  {len(filtered)/len(records)*100:>5.1f}%")
print()

# ── Show rejected examples ──
print("=" * 60)
print("REJECTED EXAMPLES (sample)")
print("=" * 60)
print("\n  Script-failures (non-Devanagari):")
for i, ratio, preview in script_fail[:5]:
    print(f"    [{labels[i]}] ratio={ratio:.2f}: {preview}...")

print("\n  Exact duplicates:")
for i in exact_fail[:5]:
    print(f"    [{labels[i]}] {records[i].get('text','')[:80]}...")

print("\n  Near-dups (within synthetic):")
for i in near_fail_within[:3]:
    print(f"    [{labels[i]}] {records[i].get('text','')[:80]}...")

print("\n  Near-dups (vs real training data):")
for i in near_fail_real[:3]:
    print(f"    [{labels[i]}] {records[i].get('text','')[:80]}...")
print()
