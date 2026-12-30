# src/yt_digest/config.py

"""Load settings from .env into module-level constants.

Other modules read these as ``config.NAME`` at call time, so the CLI and the
GUI can change them per run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import dotenv_values, find_dotenv, load_dotenv

FROZEN = bool(getattr(sys, "frozen", False))  # running from the packaged .exe

# First match wins: the folder you run from, then next to the .exe or the source
# checkout, then yt-digest/.env in your home folder. Real environment variables always beat .env values.
_FOLDER_FROM: dict[str, Path] = {}


def _load(file: str | Path) -> None:
    """Load a .env, noting which one set a folder: "./cache" means beside that file."""
    if not file or not Path(file).is_file():
        return
    for key in ("OUTPUT_DIR", "CACHE_DIR"):
        if key not in os.environ and dotenv_values(file).get(key):
            _FOLDER_FROM[key] = Path(file).resolve().parent
    load_dotenv(file)


_load(find_dotenv(usecwd=True))
if FROZEN:
    _load(Path(sys.executable).parent / ".env")
else:
    load_dotenv()
_load(Path.home() / "yt-digest" / ".env")


def _first_env(*keys: str) -> str | None:
    for k in keys:
        v = os.getenv(k)
        if v:
            return v
    return None


def _int_env(key: str) -> int | None:
    raw = os.getenv(key)
    return int(raw) if raw else None


# --- LLM (text analysis) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_API_KEY = _first_env("LLM_API_KEY", "GROQ_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_HOST = os.getenv("LLM_HOST", "http://localhost:11434")

# --- VLM (screenshot verification) ---
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "groq")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen/qwen3.8-27b")
VLM_API_KEY = _first_env("VLM_API_KEY", "GROQ_API_KEY")
VLM_BASE_URL = os.getenv("VLM_BASE_URL")
VLM_HOST = os.getenv("VLM_HOST", "http://localhost:11434")

# --- Whisper ("auto" = GPU when usable, otherwise CPU) ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "auto")
TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "faster-whisper")

# Try YouTube's own captions before Whisper. Quick mode always does.
PREFER_CAPTIONS = os.getenv("PREFER_CAPTIONS", "false").lower() == "true"

# --- Output & caching. Folders are created on first use, not on import. ---
_BASE = Path.home() / "yt-digest" if FROZEN else Path(".")


def _folder(key: str, default: str) -> Path:
    raw = os.getenv(key)
    if not raw:
        return _BASE / default
    return _FOLDER_FROM.get(key, Path(".")) / Path(raw).expanduser()


OUTPUT_DIR = _folder("OUTPUT_DIR", "output")
CACHE_DIR = _folder("CACHE_DIR", "cache")
EXPORT_PDF = os.getenv("EXPORT_PDF", "true").lower() == "true"

# --- Analyze chunking ---
# Defaults suit Groq's free tier (8,000 tokens per minute) and small local
# models. Hosted providers with bigger limits get bigger chunks automatically
# (see analyze._limits); setting either variable overrides that everywhere.
ANALYZE_MAX_SINGLE_CHARS = _int_env("ANALYZE_MAX_SINGLE_CHARS") or 20000
ANALYZE_CHUNK_TARGET_CHARS = _int_env("ANALYZE_CHUNK_TARGET_CHARS") or 12000
ANALYZE_LIMITS_SET = bool(
    os.getenv("ANALYZE_MAX_SINGLE_CHARS") or os.getenv("ANALYZE_CHUNK_TARGET_CHARS")
)

# Parallel requests. None = choose per provider (1 for Groq text and Ollama).
ANALYZE_WORKERS = _int_env("ANALYZE_WORKERS")
VLM_WORKERS = _int_env("VLM_WORKERS")

# Most frames sent to the vision model per video. 0 = no limit.
MAX_FRAME_CHECKS = int(os.getenv("MAX_FRAME_CHECKS", "40"))
