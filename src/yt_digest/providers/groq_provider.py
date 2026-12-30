# src/yt_digest/providers/groq_provider.py 
"""Groq implementation of both providers.

Groq supports structured outputs via response_format=json_schema. We pass the
schema through, Groq's constrained decoding guarantees valid JSON output.
"""
from __future__ import annotations

import base64
import json

from groq import Groq


class GroqLLMProvider:
    name = "groq"

    def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b"):
        if not api_key:
            raise ValueError("GroqLLMProvider requires an api_key")
        self.client = Groq(api_key=api_key, max_retries=4)
        self.model = model

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        max_tokens: int = 8192,
    ) -> dict:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "strict": True,
                    "schema": schema,
                },
            },
            "temperature": 0.3,
            "max_completion_tokens": max_tokens,
        }
        try:
            resp = self.client.chat.completions.create(
                **kwargs, reasoning_effort="low", include_reasoning=False,
            )
        except TypeError:
            resp = self.client.chat.completions.create(**kwargs)

        content = resp.choices[0].message.content
        if not content:
            raise ValueError(f"Groq ({self.model}) returned empty content")
        return json.loads(content)


class GroqVLMProvider:
    name = "groq"

    def __init__(self, api_key: str, model: str = "qwen/qwen3.8-27b"):
        if not api_key:
            raise ValueError("GroqVLMProvider requires an api_key")
        self.client = Groq(api_key=api_key, max_retries=4)
        self.model = model

    def classify_burst(
        self,
        images: list[bytes],
        prompt: str,
        schema: dict,
        max_tokens: int = 300,
    ) -> dict:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for raw in images:
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_completion_tokens=max_tokens,
            reasoning_effort="none",
        )
        raw_text = resp.choices[0].message.content
        if not raw_text:
            raise ValueError(f"Groq ({self.model}) returned empty content")
        return json.loads(raw_text)