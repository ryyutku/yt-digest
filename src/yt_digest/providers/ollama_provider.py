# src/yt_digest/providers/ollama_provider.py

"""Native Ollama provider — runs local models, no API key needed.

Install once:  https://ollama.com
Pull models:   ollama pull llama3.1:8b
               ollama pull qwen2.5vl:3b

Configure via .env:
    LLM_PROVIDER=ollama
    LLM_MODEL=llama3.1:8b
    LLM_HOST=http://localhost:11434
"""
from __future__ import annotations

import json

import ollama


class OllamaLLMProvider:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        if not model:
            raise ValueError("OllamaLLMProvider requires a model name")
        self.model = model
        self.host = host

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        max_tokens: int = 8192,
    ) -> dict:
        try:
            resp = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=schema,
                options={"temperature": 0.3, "num_predict": max_tokens},
            )
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Ollama LLM error: {e}") from e

        content = resp.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError(f"Ollama ({self.model}) returned empty content")
        return json.loads(content)


class OllamaVLMProvider:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        if not model:
            raise ValueError("OllamaVLMProvider requires a model name")
        self.model = model
        self.host = host

    def classify_burst(
        self,
        images: list[bytes],
        prompt: str,
        schema: dict,
        max_tokens: int = 300,
    ) -> dict:
        try:
            resp = ollama.chat(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }],
                format=schema,
                options={"temperature": 0.1, "num_predict": max_tokens},
            )
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Ollama VLM error: {e}") from e

        raw_text = resp.get("message", {}).get("content", "")
        if not raw_text:
            raise RuntimeError(f"Ollama ({self.model}) returned empty content")
        return json.loads(raw_text)