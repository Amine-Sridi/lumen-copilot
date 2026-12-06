"""List the Groq models your GROQ_API_KEY can call (reads .env)."""

import os

import httpx
from dotenv import load_dotenv

load_dotenv()
resp = httpx.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
    timeout=20,
)
resp.raise_for_status()
for m in sorted(resp.json()["data"], key=lambda m: m["id"]):
    print(f"groq/{m['id']}")
