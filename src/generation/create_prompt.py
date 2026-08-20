"""Generate the master prompt for synthetic Nepali news article generation."""

import json
import os
import random
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "prompts")

os.makedirs(PROMPTS_DIR, exist_ok=True)

# ── Load label mapping ───────────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "label_mapping.json"), encoding="utf-8") as f:
    mapping = json.load(f)

ID_TO_LABEL = {int(k): v for k, v in mapping["ID_TO_LABEL"].items()}
print("Label mapping:")
for lid, name in sorted(ID_TO_LABEL.items()):
    print(f"  {lid}: {name}")

# ── Load training data ───────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, "train_real.csv"))
print(f"\nTraining set: {len(df)} rows")

# ── Extract 5 random examples per class ──────────────────────────────────────
SAMPLES_PER_CLASS = 5
random.seed(42)

examples_by_class = {}
for label_id in sorted(ID_TO_LABEL.keys()):
    class_name = ID_TO_LABEL[label_id]
    class_df = df[df["label"] == label_id]
    n_available = len(class_df)
    n_sample = min(SAMPLES_PER_CLASS, n_available)
    sampled = class_df.sample(n=n_sample, random_state=42)["text"].tolist()
    examples_by_class[class_name] = sampled
    print(f"  {class_name:>15s}: {n_sample} examples extracted (from {n_available} total)")

# ── Build the prompt ─────────────────────────────────────────────────────────
blocks = []
for class_name, texts in examples_by_class.items():
    lines = [f"--- {class_name.upper()} ({len(texts)} examples) ---"]
    for i, text in enumerate(texts, 1):
        lines.append(f"{i}. {text}")
    blocks.append("\n".join(lines))

examples_section = "\n\n".join(blocks)

prompt = f"""**ROLE**: You are a native Nepali speaker generating diverse training data for a news topic classification model.

**CONTEXT**: Here are 5 real examples from the training dataset for each topic category:

{examples_section}

**TASK**: Generate 15 new Nepali news articles/sentences for the specified `[TARGET_CLASS]`.

**CONSTRAINTS**:
- Do NOT copy the examples verbatim.
- Ensure topic and wording diversity.
- Output **MUST** be a valid JSON array of objects: `[{{"text": "Nepali sentence", "label": "category_name"}}]`.
- Do not wrap the JSON in markdown code blocks — output raw JSON only.
- Use natural, fluent Nepali.
- The generated text should be complete sentences and news-like in style.

**OUTPUT FORMAT**: Raw JSON array only.

---
**Now generate 15 examples for the class:** `[TARGET_CLASS]`
"""

out_path = os.path.join(PROMPTS_DIR, "generation_prompt.md")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(prompt)

print(f"\nSaved prompt to {out_path}")
