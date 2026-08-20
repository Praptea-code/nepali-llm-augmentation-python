import requests, json, sys, os, re
sys.path.insert(0, os.getcwd())
from src.config import get_groq_key

api_key = get_groq_key()

with open("prompts/generation_prompt.md", encoding="utf-8") as f:
    prompt = f.read()
prompt = prompt.replace("[TARGET_CLASS]", "Sports")
prompt += "\n\nGenerate exactly 10 examples as a JSON array."

for model in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    print(f"\n=== {model} ===")
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4096, "temperature": 0.9},
        timeout=120,
    )
    print(f"Status: {resp.status_code}")
    if resp.ok:
        raw = resp.json()["choices"][0]["message"]["content"]
        # Strip thinking tags if present
        raw_clean = re.sub(r"<thinking>.*?</thinking>", "", raw, flags=re.DOTALL).strip()
        print(f"Raw length: {len(raw_clean)}")
        # Try to parse JSON
        match = re.search(r"\[.*\]", raw_clean, re.DOTALL)
        if match:
            examples = json.loads(match.group())
            print(f"Parsed {len(examples)} examples")
            for i, ex in enumerate(examples[:3], 1):
                text = ex.get("text", "")[:100]
                print(f"  {i}. [{ex.get('label')}] {text}...")
        else:
            print(f"No JSON found. Raw: {raw_clean[:300]}")
    else:
        print(f"Error: {resp.text[:200]}")
