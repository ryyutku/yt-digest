# src/yt_digest/providers/gemini_provider.py
"""Google Gemini provider."""
from __future__ import annotations

import json

from google import genai
from google.genai import types


class _GeminiBase:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-3.8-flash"):
        if not api_key:
            raise ValueError("The Gemini provider requires an api_key")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def _ask(self, contents, schema: dict, system_prompt: str | None = None) -> dict:
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        if not response.text:
            raise RuntimeError(f"Gemini ({self.model}) returned empty content")
        return json.loads(response.text)


class GeminiLLMProvider(_GeminiBase):
    def generate_json(
        self, system_prompt: str, user_prompt: str, schema: dict, max_tokens: int = 8192
    ) -> dict:
        return self._ask(user_prompt, schema, system_prompt)


class GeminiVLMProvider(_GeminiBase):
    def classify_burst(
        self, images: list[bytes], prompt: str, schema: dict, max_tokens: int = 300
    ) -> dict:
        parts = [types.Part.from_bytes(data=raw, mime_type="image/jpeg") for raw in images]
        return self._ask([*parts, prompt], schema)
