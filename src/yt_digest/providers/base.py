# src/yt_digest/providers/base.py

"""Provider interfaces. Any class implementing these protocols can be plugged in."""
from __future__ import annotations

from typing import Protocol


class LLMProvider(Protocol):
    """Text-only LLM: transcript in, structured JSON out."""

    name: str

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        max_tokens: int = 8192,
    ) -> dict:
        """Return a JSON object matching `schema`. Raise on failure."""
        ...


class VLMProvider(Protocol):
    """Vision-language model: 3 images in, structured verdict out."""

    name: str

    def classify_burst(
        self,
        images: list[bytes],
        prompt: str,
        schema: dict,
        max_tokens: int = 300,
    ) -> dict:
        """Return a JSON object matching `schema`. Raise on failure."""
        ...