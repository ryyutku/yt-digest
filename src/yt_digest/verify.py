# src/yt_digest/verify.py

"""Ask a vision model which captured frames are worth keeping.

Verdicts are cached per provider and model in CACHE_DIR/verify/{video_id}.v2.json.
Failed requests are never cached, so the next run tries them again.
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from yt_digest import config
from yt_digest.capture import FrameBurst
from yt_digest.history import cache_file, read_json, write_json
from yt_digest.models import Screenshot
from yt_digest.providers import get_vlm_provider
from yt_digest.providers.base import VLMProvider

VLM_IMAGE_MAX_WIDTH = 640
_GIVE_UP_AFTER = 3  # failures in a row, with no success, before stopping

PROMPT = """Decide if this video frame belongs in study notes.

keep: it shows code, a chart, a diagram, a slide with content, a whiteboard, a terminal, a table, or a formula.
discard: it only shows a person talking, an intro, outro or title card, a logo, a transition, or a mostly blank screen.
When uncertain, discard.

Return JSON with exactly two fields:
- verdict: "keep" or "discard"
- description: what this frame shows, in under 15 words, naming the topic"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["keep", "discard"]},
        "description": {"type": "string"},
    },
    "required": ["verdict", "description"],
    "additionalProperties": False,
}


def _downscale_bytes(path: Path) -> bytes:
    from PIL import Image

    with Image.open(path) as img:
        if img.width > VLM_IMAGE_MAX_WIDTH:
            height = int(img.height * VLM_IMAGE_MAX_WIDTH / img.width)
            img = img.resize((VLM_IMAGE_MAX_WIDTH, height), Image.LANCZOS)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _is_fatal_error(e: Exception) -> bool:
    """Bad keys, unknown models and exhausted quotas won't fix themselves."""
    if getattr(e, "status_code", None) in (401, 403, 404, 429):
        return True
    msg = str(e).lower()
    return any(m in msg for m in (
        "rate limit", "quota", "invalid api key", "authentication", "unauthorized",
    ))


def _workers(provider: VLMProvider) -> int:
    if config.VLM_WORKERS:
        return config.VLM_WORKERS
    return 1 if provider.name == "ollama" else 4


def _to_screenshot(burst: FrameBurst, entry: dict) -> Screenshot | None:
    if entry.get("verdict") != "keep":
        return None
    return Screenshot(
        timestamp=burst.candidate.timestamp,
        original_llm_ts=burst.candidate.original_llm_ts,
        path=str(burst.frames[burst.best]),
        caption=str(entry.get("description", ""))[:200],
        verified=True,
    )


def verify_all(
    bursts: list[FrameBurst],
    video_id: str,
    vlm_provider: VLMProvider | None = None,
    warnings: list[str] | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> list[Screenshot]:
    """Return the frames worth keeping. Problems are appended to `warnings`."""
    if not bursts:
        return []
    if vlm_provider is None:
        vlm_provider = get_vlm_provider()

    path = cache_file("verify", f"{video_id}.v2")
    cache = read_json(path) or {}
    prefix = f"{vlm_provider.name}|{getattr(vlm_provider, 'model', '')}"

    def key(burst: FrameBurst) -> str:
        return f"{prefix}|{burst.frames[burst.best].name}"

    todo = [b for b in bursts if key(b) not in cache]
    print(f"[verify] {len(todo)} frames to check with {prefix}, "
          f"{len(bursts) - len(todo)} already cached")

    failures = done = succeeded = 0
    last_error = ""
    pool = ThreadPoolExecutor(max_workers=_workers(vlm_provider))
    try:
        futures = {
            pool.submit(
                lambda b: vlm_provider.classify_burst(
                    [_downscale_bytes(b.frames[b.best])], PROMPT, RESPONSE_SCHEMA
                ), burst
            ): burst
            for burst in todo
        }
        for future in as_completed(futures):
            burst = futures[future]
            done += 1
            try:
                answer = future.result()
                if answer.get("verdict") not in ("keep", "discard"):
                    raise ValueError(f"unexpected answer: {answer}")
            except Exception as e:  # noqa: BLE001 - one bad frame must not end the run
                failures += 1
                last_error = str(e)[:200]
                print(f"[verify] {done}/{len(todo)} failed: {last_error}")
                if _is_fatal_error(e) or (not succeeded and failures >= _GIVE_UP_AFTER):
                    print("[verify] stopping early")
                    failures += len(todo) - done
                    break
            else:
                succeeded += 1
                cache[key(burst)] = {
                    "verdict": answer["verdict"],
                    "description": str(answer.get("description", "")),
                }
                print(f"[verify] {done}/{len(todo)} {answer['verdict']}")
            if on_progress:
                on_progress(done / len(todo))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if succeeded:
            write_json(path, cache)

    if failures and warnings is not None:
        warnings.append(
            f"{failures} of {len(todo)} screenshot checks failed "
            f"({prefix.replace('|', ' ')}): {last_error}"
        )

    shots = [_to_screenshot(b, cache[key(b)]) for b in bursts if key(b) in cache]
    kept = sorted((s for s in shots if s), key=lambda s: s.timestamp)
    print(f"[verify] {len(kept)} kept of {len(bursts)}")
    return kept
