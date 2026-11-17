# src/yt_digest/providers/anthropic_provider.py
"""Anthropic Claude provider."""
from __future__ import annotations
import json
from anthropic import Anthropic

class AnthropicLLMProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-opus-4-6"):
        if not api_key:
            raise ValueError("AnthropicLLMProvider requires an api_key")
        self.client = Anthropic(api_key=api_key)
        self.model = model

    def generate_json(self, system_prompt: str, user_prompt: str, schema: dict, max_tokens: int = 8192) -> dict:
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=max_tokens,
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        content = response.content[0].text
        if not content:
            raise RuntimeError(f"Anthropic ({self.model}) returned empty content")
        return json.loads(content)