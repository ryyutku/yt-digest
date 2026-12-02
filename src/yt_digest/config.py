# src/yt_digest/config.py

"""Load settings from .env into typed module-level constants."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _first_env(*keys: str) -> str | None:
    for k in keys:
        v = os.getenv(k)
        if v:
            return v
    return None


# --- LLM (text analysis) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_API_KEY = _first_env("LLM_API_KEY", "GROQ_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")  # used by openai-compat later
LLM_HOST = os.getenv("LLM_HOST", "http://localhost:11434")  # used by ollama later

# --- VLM (screenshot verification) ---
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "groq")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen/qwen3.8-27b")
VLM_API_KEY = _first_env("VLM_API_KEY", "GROQ_API_KEY")
VLM_BASE_URL = os.getenv("VLM_BASE_URL")
VLM_HOST = os.getenv("VLM_HOST", "http://localhost:11434")

# --- Whisper ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "faster-whisper")

# --- Output & caching ---
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", "./cache"))
EXPORT_PDF = os.getenv("EXPORT_PDF", "true").lower() == "true"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# --- Analyze chunking (override via .env for higher-tier providers) ---
# Defaults are tuned for Groq free tier (8,000 TPM).
# For providers with larger limits (Groq Dev, Anthropic, OpenAI), raise these:
#   ANALYZE_MAX_SINGLE_CHARS=80000
#   ANALYZE_CHUNK_TARGET_CHARS=50000
ANALYZE_MAX_SINGLE_CHARS = int(os.getenv("ANALYZE_MAX_SINGLE_CHARS", "20000"))
ANALYZE_CHUNK_TARGET_CHARS = int(os.getenv("ANALYZE_CHUNK_TARGET_CHARS", "12000"))