"""Shorten the few-shot examples in the generation prompt to 2 sentences each."""

import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

PROMPT_PATH = "prompts/generation_prompt.md"


def shorten_example(text: str, min_chars: int = 15) -> str:
    """Keep first 2 Nepali sentences; if result < min_chars, keep 3."""
    text = text.strip()
    # Split on Nepali sentence endings: । ? !
    sentences = re.split(r'(?<=[।?!])\s*', text)
    sentences = [s for s in sentences if s.strip()]

    if len(sentences) >= 2:
        shortened = (sentences[0] + " " + sentences[1]).strip()
    elif sentences:
        shortened = sentences[0].strip()
    else:
        return text[:80] + "..."

    if len(shortened) < min_chars and len(sentences) >= 3:
        shortened = (sentences[0] + " " + sentences[1] + " " + sentences[2]).strip()

    return shortened


# ── Load ─────────────────────────────────────────────────────────────────────
with open(PROMPT_PATH, encoding="utf-8") as f:
    content = f.read()

old_len = len(content)

# ── Shorten numbered examples ────────────────────────────────────────────────
# Match lines like "1. <text>" — capture the number and the rest
pattern = re.compile(r'^(\d+\.\s+)(.+)$', re.MULTILINE)
count = 0
first_five = []


def replace_example(m):
    global count
    prefix = m.group(1)
    body = m.group(2)
    shortened = shorten_example(body)
    count += 1
    if count <= 5:
        first_five.append((prefix.strip(), shortened))
    return prefix + shortened


new_content = pattern.sub(replace_example, content)

# ── Update TASK line ────────────────────────────────────────────────────────
new_content = re.sub(
    r'\*\*TASK\*\*:.*',
    '**TASK**: Generate 15 short Nepali news snippets (2-3 complete sentences each, max 50 words) for the specified `[TARGET_CLASS]`.',
    new_content,
)

# ── Add short-output constraint ─────────────────────────────────────────────
new_content = re.sub(
    r'(\- Ensure topic and wording diversity\.)',
    r'\1\n- The generated text must be SHORT: 2-3 complete sentences, approximately 50 words maximum per example.',
    new_content,
)

# ── Save ─────────────────────────────────────────────────────────────────────
with open(PROMPT_PATH, "w", encoding="utf-8") as f:
    f.write(new_content)

new_len = len(new_content)

# ── Report ───────────────────────────────────────────────────────────────────
print(f"Shortened {count} examples.")
print(f"Old prompt: {old_len:,} chars")
print(f"New prompt: {new_len:,} chars")
print(f"Reduction:  {old_len - new_len:,} chars ({(old_len - new_len) / old_len * 100:.1f}%)\n")

print("First 5 shortened examples:")
for prefix, text in first_five:
    word_count = len(text.split())
    print(f"\n  {prefix} ({word_count} words)")
    # Truncate for display if needed
    display = text if len(text) <= 200 else text[:197] + "..."
    print(f"    {display}")
