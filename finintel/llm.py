"""Optional LLM for insight wording. Any OpenAI-compatible endpoint, plain requests.

All providers below have a free option. With LLM_PROVIDER=none (the default)
the engine writes insights from templates and never calls a model.
"""

from __future__ import annotations

import logging
import os
import time

import requests

log = logging.getLogger(__name__)

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "ollama": (os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), None, "llama3.1"),
    "openai_compat": (os.environ.get("LLM_BASE_URL", ""), "LLM_API_KEY", os.environ.get("LLM_MODEL", "")),
}


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.http = requests.Session()

    def complete(self, prompt: str, system: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "temperature": 0.2,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}]}
        for attempt in range(3):
            resp = self.http.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
            if resp.status_code == 429 and attempt < 2:  # free tiers rate-limit; back off
                time.sleep(5 * 2**attempt)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        raise RuntimeError("LLM still rate-limited after retries")


def get_llm(provider: str | None = None) -> LLM | None:
    provider = (provider or os.environ.get("LLM_PROVIDER", "none")).lower()
    if provider in ("", "none"):
        return None
    if provider not in PROVIDERS:
        log.warning("Unknown LLM_PROVIDER %r; insights will use templates", provider)
        return None
    base, key_env, model = PROVIDERS[provider]
    key = os.environ.get(key_env) if key_env else None
    if key_env and not key:
        log.warning("LLM_PROVIDER=%s but %s is empty; insights will use templates", provider, key_env)
        return None
    if not base or not (os.environ.get("LLM_MODEL") or model):
        log.warning("LLM_PROVIDER=%s needs LLM_BASE_URL and LLM_MODEL", provider)
        return None
    return LLM(base, os.environ.get("LLM_MODEL") or model, key)
