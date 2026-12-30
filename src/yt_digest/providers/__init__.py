# src/yt_digest/providers/__init__.py

"""Provider factory. Add new providers here — nothing else in the codebase changes.

Provider SDKs are slow to import, so each one is loaded only when selected.
"""
from __future__ import annotations

from yt_digest import config
from yt_digest.providers.base import LLMProvider, VLMProvider

PROVIDERS = ("groq", "anthropic", "gemini", "openai-compat", "ollama")
_OLLAMA_HOST = "http://localhost:11434"


def _classes(provider: str) -> tuple[type, type]:
    if provider == "groq":
        from yt_digest.providers.groq_provider import GroqLLMProvider, GroqVLMProvider
        return GroqLLMProvider, GroqVLMProvider
    if provider == "openai-compat":
        from yt_digest.providers.openai_compat_provider import (
            OpenAICompatLLMProvider,
            OpenAICompatVLMProvider,
        )
        return OpenAICompatLLMProvider, OpenAICompatVLMProvider
    if provider == "ollama":
        from yt_digest.providers.ollama_provider import OllamaLLMProvider, OllamaVLMProvider
        return OllamaLLMProvider, OllamaVLMProvider
    if provider == "anthropic":
        from yt_digest.providers.anthropic_provider import (
            AnthropicLLMProvider,
            AnthropicVLMProvider,
        )
        return AnthropicLLMProvider, AnthropicVLMProvider
    if provider == "gemini":
        from yt_digest.providers.gemini_provider import GeminiLLMProvider, GeminiVLMProvider
        return GeminiLLMProvider, GeminiVLMProvider
    raise ValueError(f"Unknown provider '{provider}'. Supported: {', '.join(PROVIDERS)}.")


def make_provider(
    kind: str, provider: str, model: str, api_key: str | None = None, url: str | None = None
):
    """Build a provider. `kind` is "llm" or "vlm"; `url` is a base URL or Ollama host."""
    provider = provider.lower()
    if provider in ("openai", "compat"):
        provider = "openai-compat"
    cls = _classes(provider)[0 if kind == "llm" else 1]
    if provider in ("groq", "anthropic", "gemini") and not api_key:
        raise ValueError(
            f"No API key for {provider}. Set {kind.upper()}_API_KEY in a .env file "
            "or the environment."
        )
    if provider == "ollama":
        return cls(model=model, host=url or _OLLAMA_HOST)
    if provider == "openai-compat":
        return cls(api_key=api_key or "", model=model, base_url=url)
    return cls(api_key=api_key or "", model=model)


def get_llm_provider() -> LLMProvider:
    url = config.LLM_HOST if config.LLM_PROVIDER.lower() == "ollama" else config.LLM_BASE_URL
    return make_provider("llm", config.LLM_PROVIDER, config.LLM_MODEL, config.LLM_API_KEY, url)


def get_vlm_provider() -> VLMProvider:
    url = config.VLM_HOST if config.VLM_PROVIDER.lower() == "ollama" else config.VLM_BASE_URL
    return make_provider("vlm", config.VLM_PROVIDER, config.VLM_MODEL, config.VLM_API_KEY, url)
