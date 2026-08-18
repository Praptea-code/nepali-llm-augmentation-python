import os
from dotenv import load_dotenv

# Load the .env file located in the root directory
load_dotenv()

def get_gemini_key():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY not found in .env file!")
    return key

def get_groq_key():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY not found in .env file!")
    return key

def get_hf_token():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN not found in .env file!")
    return token

# Quick test for you to run
if __name__ == "__main__":
    print("Gemini Key loaded:", get_gemini_key()[:10] + "...")
    print("Groq Key loaded:", get_groq_key()[:10] + "...")
    print("HF Token loaded:", get_hf_token()[:10] + "...")