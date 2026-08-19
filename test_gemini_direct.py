"""One-shot Gemini API test — no retries, no loops."""

import sys, os, requests, json

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_gemini_key

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
payload = {
    "contents": [{"parts": [{"text": "Say hello"}]}],
    "generationConfig": {"maxOutputTokens": 64},
}

print("Sending request...", flush=True)
try:
    resp = requests.post(
        url,
        params={"key": get_gemini_key()},
        json=payload,
        timeout=30,
    )
    print(f"Status: {resp.status_code}\n")
    if resp.ok:
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        print(f"Response: {text}")
    else:
        print("Full error body:")
        print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
except Exception as e:
    print(f"Exception: {type(e).__name__}: {e}")
