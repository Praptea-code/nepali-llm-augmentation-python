"""02_create_prompt.py

Extract 5 high-quality real examples per class from the real training set
and create the few-shot generation prompt template.
"""

import os
import pandas as pd
import re

# ── paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROMPT_DIR = os.path.join(PROJECT_ROOT, "prompts")

os.makedirs(PROMPT_DIR, exist_ok=True)

# ── 1. Load the real training set ─────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, "train_real.csv"))

# ── 2. Define the label mapping ────────────────────────────────────────────
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

# ── 3. QUALITY FILTER: Remove bad examples BEFORE picking few-shot anchors ──
print("--- Filtering low-quality training examples ---")

def is_good_sentence(text):
    """Check if a sentence is high-quality enough to be a few-shot example."""
    text = str(text).strip()
    
    # Must be at least 30 characters long (avoid fragments)
    if len(text) < 30:
        return False
    
    # Must have at least 5 words (avoid fragments)
    if len(text.split()) < 5:
        return False
    
    # Avoid text with censorship (****)
    if "****" in text:
        return False
    
    # Avoid text that is just a list of keywords (no verbs)
    if not re.search(r'[छन्।छ]', text):  # Basic Nepali verb/punctuation check
        return False
    
    # Avoid text that starts with a number or bullet point
    if re.match(r'^[\d\-\*•]', text):
        return False
    
    return True

# Apply the filter
df_clean = df[df['text'].apply(is_good_sentence)].copy()

print(f"Total training examples: {len(df)}")
print(f"Passed quality filter:  {len(df_clean)}")
print(f"Removed:                {len(df) - len(df_clean)} ({100 * (len(df) - len(df_clean)) / len(df):.1f}%)")

# ── 4. Extract 5 random examples per class ────────────────────────────────
few_shot_examples = {}

for label_id, label_name in LABEL_NAMES.items():
    class_df = df_clean[df_clean["label"] == label_id]
    if len(class_df) >= 5:
        samples = class_df.sample(n=5, random_state=42)["text"].tolist()
    else:
        samples = class_df["text"].tolist()  # take all if less than 5
    few_shot_examples[label_name] = samples

# ── 5. Build the prompt template ──────────────────────────────────────────
prompt_lines = []
prompt_lines.append("**ROLE**: You are a native Nepali speaker generating diverse training data for a sentiment classification model.")
prompt_lines.append("")
prompt_lines.append("**CONTEXT**: Here are 5 real examples from the training dataset for each sentiment class:")
prompt_lines.append("")

for label_name, examples in few_shot_examples.items():
    prompt_lines.append(f"--- {label_name.upper()} ({len(examples)} examples) ---")
    for i, ex in enumerate(examples, 1):
        prompt_lines.append(f"{i}. {ex}")
    prompt_lines.append("")

prompt_lines.append("**TASK**: Generate 15 new Nepali sentences for the specified `[TARGET_CLASS]`.")
prompt_lines.append("")
prompt_lines.append("**CONSTRAINTS**:")
prompt_lines.append("- Do NOT copy the examples verbatim.")
prompt_lines.append("- Ensure topic and wording diversity.")
prompt_lines.append("- Output **MUST** be a valid JSON array of objects: `[{\"text\": \"Nepali sentence\", \"label\": \"class\"}]`.")
prompt_lines.append("- Do not wrap the JSON in markdown code blocks — output raw JSON only.")
prompt_lines.append("- Use natural, fluent Nepali.")
prompt_lines.append("- The generated sentences should be complete sentences (not fragments).")
prompt_lines.append("")
prompt_lines.append("**OUTPUT FORMAT**: Raw JSON array only.")
prompt_lines.append("")
prompt_lines.append("---")
prompt_lines.append("**Now generate 15 examples for the class:** `[TARGET_CLASS]`")

prompt_content = "\n".join(prompt_lines)

# ── 6. Save the prompt ─────────────────────────────────────────────────────
prompt_path = os.path.join(PROMPT_DIR, "generation_prompt.md")
with open(prompt_path, "w", encoding="utf-8") as f:
    f.write(prompt_content)

print(f"\n✅ Prompt saved to: {prompt_path}")
print(f"\n--- Preview (first 5 examples from each class) ---")
for label_name, examples in few_shot_examples.items():
    print(f"\n{label_name.upper()}:")
    for ex in examples:
        print(f"  - {ex[:80]}..." if len(ex) > 80 else f"  - {ex}")