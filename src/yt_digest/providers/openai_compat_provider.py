# src/yt_digest/providers/openai_compat_provider.py


"""OpenAI-compatible provider — works with any API that implements the
OpenAI chat completions spec.

Coverage: OpenAI, Together, Fireworks, DeepInfra, Perplexity, Groq via /v1,
LM Studio, vLLM, LocalAI, LiteLLM proxy, Ollama via /v1 endpoint, and any
OpenAI-compatible proxy.

Configure via .env:
    LLM_PROVIDER=openai-compat
    LLM_BASE_URL=https://api.openai.com/v1
    LLM_MODEL=gpt-4o
    LLM_API_KEY=sk-...
"""
from __future__ import annotations

import json

from openai import OpenAI

_JSON_SCHEMA_UNSUPPORTED = (400, 404, 422)


def _limits(base_url: str, max_tokens: int, temperature: float) -> dict:
    """OpenAI's newer models reject max_tokens and temperature, and count their
    hidden reasoning as output. Other servers still expect the older settings."""
    if "api.openai.com" in base_url:
        return {"max_completion_tokens": max_tokens + 8000}
    return {"max_tokens": max_tokens, "temperature": temperature}


def _schema_hint(schema: dict) -> str:
    return (
        "\n\nReturn ONLY a JSON object matching this schema exactly:\n"
        + json.dumps(schema, indent=2)
    )


class OpenAICompatLLMProvider:
    name = "openai-compat"

    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        if not model:
            raise ValueError("OpenAICompatLLMProvider requires a model name")
        if not base_url:
            raise ValueError("OpenAICompatLLMProvider requires a base_url")
        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self.model = model
        self.base_url = base_url

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        max_tokens: int = 8192,
    ) -> dict:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "output",
                        "strict": True,
                        "schema": schema,
                    },
                },
                **_limits(self.base_url, max_tokens, 0.3),
            )
        except Exception as e:  # noqa: BLE001
            status = getattr(e, "status_code", None)
            if status not in _JSON_SCHEMA_UNSUPPORTED:
                raise
            messages[1]["content"] = user_prompt + _schema_hint(schema)
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
                **_limits(self.base_url, max_tokens, 0.3),
            )

        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError(f"{self.name} ({self.model}) returned empty content")
        return json.loads(content)


class OpenAICompatVLMProvider:
    name = "openai-compat"

    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        if not model:
            raise ValueError("OpenAICompatVLMProvider requires a model name")
        if not base_url:
            raise ValueError("OpenAICompatVLMProvider requires a base_url")
        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self.model = model
        self.base_url = base_url

    def classify_burst(
        self,
        images: list[bytes],
        prompt: str,
        schema: dict,
        max_tokens: int = 300,
    ) -> dict:
        import base64

        content: list[dict] = [
            {"type": "text", "text": prompt + _schema_hint(schema)}
        ]
        for raw in images:
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                **_limits(self.base_url, max_tokens, 0.1),
            )
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"{self.name} VLM error: {e}") from e

        raw_text = resp.choices[0].message.content
        if not raw_text:
            raise RuntimeError(f"{self.name} ({self.model}) returned empty content")
        return json.loads(raw_text)