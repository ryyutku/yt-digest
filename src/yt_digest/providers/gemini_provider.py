# src/yt_digest/providers/gemini_provider.py
"""Google Gemini provider."""
from __future__ import annotations
import json
from google import genai
from google.genai import types

class GeminiLLMProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-3.8-flash"):
        if not api_key:
            raise ValueError("GeminiLLMProvider requires an api_key")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate_json(self, system_prompt: str, user_prompt: str, schema: dict, max_tokens: int = 8192) -> dict:
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        content = response.text
        if not content:
            raise RuntimeError(f"Gemini ({self.model}) returned empty content")
        return json.loads(content)