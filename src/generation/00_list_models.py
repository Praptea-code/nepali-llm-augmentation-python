import requests, sys, os
sys.path.insert(0, os.getcwd())
from src.config import get_gemini_key, get_groq_key

# List Gemini models
api_key = get_gemini_key()
resp = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=30)
print("=== Gemini models ===")
if resp.ok:
    for m in resp.json().get("models", []):
        name = m["name"]
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" in methods:
            print(f"  {name}")
else:
    print(resp.text[:500])

# List Groq models
api_key = get_groq_key()
resp = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
print("\n=== Groq models ===")
if resp.ok:
    for m in resp.json().get("data", []):
        print(f"  {m['id']}")
else:
    print(resp.text[:500])
