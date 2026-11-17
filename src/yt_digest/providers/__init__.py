# src/yt_digest/providers/__init__.py

"""Provider factory. Add new providers here — nothing else in the codebase changes."""
from __future__ import annotations

from yt_digest import config
from yt_digest.providers.base import LLMProvider, VLMProvider
from yt_digest.providers.groq_provider import GroqLLMProvider, GroqVLMProvider


def get_llm_provider() -> LLMProvider:
    provider = config.LLM_PROVIDER.lower()

    if provider == "groq":
        return GroqLLMProvider(api_key=config.LLM_API_KEY, model=config.LLM_MODEL)

    if provider in ("openai-compat", "openai", "compat"):
        from yt_digest.providers.openai_compat_provider import OpenAICompatLLMProvider
        return OpenAICompatLLMProvider(
            api_key=config.LLM_API_KEY or "",
            model=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
        )

    if provider == "ollama":
        from yt_digest.providers.ollama_provider import OllamaLLMProvider
        return OllamaLLMProvider(model=config.LLM_MODEL, host=config.LLM_HOST)

    if provider == "anthropic":
        from yt_digest.providers.anthropic_provider import AnthropicLLMProvider
        return AnthropicLLMProvider(
            api_key=config.LLM_API_KEY or "", model=config.LLM_MODEL
        )

    if provider == "gemini":
        from yt_digest.providers.gemini_provider import GeminiLLMProvider
        return GeminiLLMProvider(
            api_key=config.LLM_API_KEY or "", model=config.LLM_MODEL
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER='{provider}'. "
        f"Supported: groq, openai-compat, ollama, anthropic, gemini."
    )


def get_vlm_provider() -> VLMProvider:
    provider = config.VLM_PROVIDER.lower()

    if provider == "groq":
        return GroqVLMProvider(api_key=config.VLM_API_KEY, model=config.VLM_MODEL)

    if provider in ("openai-compat", "openai", "compat"):
        from yt_digest.providers.openai_compat_provider import OpenAICompatVLMProvider
        return OpenAICompatVLMProvider(
            api_key=config.VLM_API_KEY or "",
            model=config.VLM_MODEL,
            base_url=config.VLM_BASE_URL,
        )

    if provider == "ollama":
        from yt_digest.providers.ollama_provider import OllamaVLMProvider
        return OllamaVLMProvider(model=config.VLM_MODEL, host=config.VLM_HOST)

    if provider == "anthropic":
        from yt_digest.providers.anthropic_provider import AnthropicVLMProvider
        return AnthropicVLMProvider(
            api_key=config.VLM_API_KEY or "", model=config.VLM_MODEL
        )

    if provider == "gemini":
        from yt_digest.providers.gemini_provider import GeminiVLMProvider
        return GeminiVLMProvider(
            api_key=config.VLM_API_KEY or "", model=config.VLM_MODEL
        )

    raise ValueError(
        f"Unknown VLM_PROVIDER='{provider}'. "
        f"Supported: groq, openai-compat, ollama, anthropic, gemini."
    )