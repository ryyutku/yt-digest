# src/yt_digest/providers/ollama_provider.py

"""Native Ollama provider — runs local models, no API key needed.

Install once:  https://ollama.com
Pull models:   ollama pull moondream
               ollama pull qwen3-vl:4b
               ollama pull qwen2.5vl:3b-q4_K_M

Configure via .env:
    VLM_PROVIDER=ollama
    VLM_MODEL=moondream
    VLM_HOST=http://localhost:11434
"""
from __future__ import annotations

import json
import re

import ollama

# Qwen3 and some newer models have a "thinking" mode that consumes tokens
# before producing output. If num_predict is too low, they run out of tokens
# mid-thought and return empty content. We disable thinking where possible
# and give enough budget to survive it if it sneaks through.
_VLM_NUM_PREDICT = 1500
_LLM_NUM_PREDICT = 8192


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
        max_tokens: int = _LLM_NUM_PREDICT,
    ) -> dict:
        try:
            resp = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format=schema,
                options={
                    "temperature": 0.3,
                    "num_predict": max_tokens,
                    "think": False,  # disable Qwen3 thinking mode
                },
            )
        except TypeError:
            # Older Ollama SDK doesn't accept "think" — retry without it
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

        msg = resp.get("message", {}) or {}
        content = (msg.get("content") or "").strip()

        # Fallback: some models put the answer in `thinking` when think=False fails
        if not content:
            thinking = (msg.get("thinking") or "").strip()
            if thinking:
                content = thinking

        if not content:
            raise RuntimeError(
                f"Ollama ({self.model}) returned empty content. "
                f"If using qwen3, try increasing num_predict or use moondream."
            )

        try:
            return _extract_json(content)
        except ValueError as e:
            raise RuntimeError(f"Ollama ({self.model}) returned non-JSON: {e}") from e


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
        max_tokens: int = _VLM_NUM_PREDICT,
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
                options={
                    "temperature": 0.1,
                    "num_predict": max_tokens,
                    "think": False,
                },
            )
        except TypeError:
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

        msg = resp.get("message", {}) or {}
        content = (msg.get("content") or "").strip()

        if not content:
            thinking = (msg.get("thinking") or "").strip()
            if thinking:
                content = thinking

        if not content:
            raise RuntimeError(
                f"Ollama VLM ({self.model}) returned empty content — likely "
                f"thinking mode consumed all {max_tokens} tokens. "
                f"Try: ollama pull moondream (2B, no thinking)"
            )

        try:
            return _extract_json(content)
        except ValueError as e:
            raise RuntimeError(f"Ollama VLM ({self.model}) returned non-JSON: {e}") from e