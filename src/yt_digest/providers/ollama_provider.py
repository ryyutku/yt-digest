# src/yt_digest/providers/ollama_provider.py

"""Native Ollama provider — runs local models, no API key needed.

Install once:  https://ollama.com
Pull models:   ollama pull qwen2.5vl:3b      (screenshots)
               ollama pull llama3.1:8b       (summaries)

Configure via .env:
    VLM_PROVIDER=ollama
    VLM_MODEL=qwen2.5vl:3b
    VLM_HOST=http://localhost:11434
"""
from __future__ import annotations

import json
import re

import ollama

_LLM_NUM_PREDICT = 8192
_VLM_NUM_PREDICT = 400
_KEEP_ALIVE = "10m"  # loading a model can take longer than using it


def _extract_json(text: str) -> dict:
    """Best-effort JSON extraction. Handles stray markdown fences and preamble."""
    if not text:
        raise ValueError("empty response")
    text = text.strip()

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    if text.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", text)
        stripped = re.sub(r"\s*```$", "", stripped)
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            text = stripped

    # Find the last {...} block (models sometimes think out loud first)
    matches = re.findall(r"\{[\s\S]*\}", text)
    for candidate in reversed(matches):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise ValueError(f"no JSON found in response: {text[:200]}")


class _OllamaBase:
    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        if not model:
            raise ValueError("The Ollama provider requires a model name")
        self.model = model
        self.host = host
        self.client = ollama.Client(host=host, timeout=600)

    def _ask(
        self, messages: list[dict], schema: dict, temperature: float,
        max_tokens: int, num_ctx: int,
    ) -> dict:
        try:
            resp = self.client.chat(
                model=self.model,
                messages=messages,
                format=schema,
                think=False,  # thinking would use up the output budget
                keep_alive=_KEEP_ALIVE,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    # Ollama silently cuts prompts that exceed its default.
                    "num_ctx": num_ctx,
                },
            )
        except ConnectionError as e:
            raise RuntimeError(f"Ollama is not running at {self.host}") from e
        except ollama.ResponseError as e:
            hint = f" Run: ollama pull {self.model}" if e.status_code == 404 else ""
            raise RuntimeError(f"Ollama error: {e.error}{hint}") from e

        content = (resp.message.content or resp.message.thinking or "").strip()
        if not content:
            raise RuntimeError(f"Ollama ({self.model}) returned empty content")
        try:
            return _extract_json(content)
        except ValueError as e:
            raise RuntimeError(f"Ollama ({self.model}) returned non-JSON: {e}") from e


class OllamaLLMProvider(_OllamaBase):
    def generate_json(
        self, system_prompt: str, user_prompt: str, schema: dict,
        max_tokens: int = _LLM_NUM_PREDICT,
    ) -> dict:
        needed = (len(system_prompt) + len(user_prompt)) // 3 + max_tokens
        num_ctx = min(-(-needed // 2048) * 2048, 32768)
        return self._ask(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            schema, 0.3, max_tokens, num_ctx,
        )


class OllamaVLMProvider(_OllamaBase):
    def preload(self) -> None:
        """Load the model into memory ahead of the first request."""
        self.client.generate(
            model=self.model, prompt="", keep_alive=_KEEP_ALIVE, options={"num_ctx": 2048}
        )

    def classify_burst(
        self, images: list[bytes], prompt: str, schema: dict,
        max_tokens: int = _VLM_NUM_PREDICT,
    ) -> dict:
        return self._ask(
            [{"role": "user", "content": prompt, "images": images}],
            schema, 0.1, max_tokens, 2048 * max(1, len(images)),
        )
