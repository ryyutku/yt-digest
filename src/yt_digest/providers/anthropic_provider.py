# src/yt_digest/providers/anthropic_provider.py
"""Anthropic Claude provider."""
from __future__ import annotations

import base64
import json

from anthropic import Anthropic

# Newer Claude models think before answering, and that counts towards
# max_tokens. Leave room so the answer itself is never cut off.
_THINKING_ROOM = 8000


class _AnthropicBase:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-opus-4-6"):
        if not api_key:
            raise ValueError("The Anthropic provider requires an api_key")
        self.client = Anthropic(api_key=api_key, max_retries=4)
        self.model = model

    def _ask(self, content, schema: dict, max_tokens: int, **kwargs) -> dict:
        response = self.client.messages.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens + _THINKING_ROOM,
            output_config={"format": {"type": "json_schema", "schema": schema}},
            **kwargs,
        )
        if response.stop_reason not in ("end_turn", "stop_sequence"):
            raise RuntimeError(f"Claude ({self.model}) stopped early: {response.stop_reason}")
        text = next((b.text for b in response.content if b.type == "text"), "")
        if not text:
            raise RuntimeError(f"Claude ({self.model}) returned empty content")
        return json.loads(text)


class AnthropicLLMProvider(_AnthropicBase):
    def generate_json(
        self, system_prompt: str, user_prompt: str, schema: dict, max_tokens: int = 8192
    ) -> dict:
        return self._ask(user_prompt, schema, max_tokens, system=system_prompt)


class AnthropicVLMProvider(_AnthropicBase):
    def classify_burst(
        self, images: list[bytes], prompt: str, schema: dict, max_tokens: int = 300
    ) -> dict:
        content: list[dict] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(raw).decode("ascii"),
                },
            }
            for raw in images
        ]
        content.append({"type": "text", "text": prompt})
        return self._ask(content, schema, max_tokens)
