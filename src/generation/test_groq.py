import requests, sys, os
sys.path.insert(0, os.getcwd())
from src.config import get_groq_key

api_key = get_groq_key()

for model in ["qwen/qwen3.6-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": "Say hello in 3 words"}], "max_tokens": 50},
        timeout=30,
    )
    print(f"{model}: {resp.status_code}")
    if resp.ok:
        print(f"  -> {resp.json()['choices'][0]['message']['content'][:100]}")
    else:
        print(f"  -> {resp.text[:200]}")

# Now test with full-size prompt
print("\n--- Testing with full prompt (~12KB) ---")
with open("prompts/generation_prompt.md", encoding="utf-8") as f:
    prompt = f.read()
prompt = prompt.replace("[TARGET_CLASS]", "Sports")
prompt += "\n\nGenerate exactly 10 examples."
print(f"Prompt size: {len(prompt)} chars")

for model in ["qwen/qwen3.6-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4096, "temperature": 0.9},
        timeout=60,
    )
    print(f"{model}: {resp.status_code}")
    if resp.ok:
        print(f"  -> {resp.json()['choices'][0]['message']['content'][:200]}")
    else:
        print(f"  -> {resp.text[:300]}")
