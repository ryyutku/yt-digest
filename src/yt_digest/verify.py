# src/yt_digest/verify.py

"""Verify frame bursts via a VLM provider. Keep the best frame per burst.

Caches verdicts to CACHE_DIR/verify/{video_id}.json so re-runs never pay twice.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from yt_digest.capture import FrameBurst
from yt_digest.config import CACHE_DIR
from yt_digest.models import Screenshot
from yt_digest.providers import get_vlm_provider
from yt_digest.providers.base import VLMProvider

VLM_IMAGE_MAX_WIDTH = 400  # 400px is enough for keep/discard classification

PROMPT = """You are reviewing 3 frames captured from the SAME moment in a technical video, at +2, +4, and +6 seconds after a timestamp. Pick the single best frame, or discard all three.

KEEP if any frame shows: code, a chart, a diagram, a slide with content text, a whiteboard, a terminal, a table, or a math formula.
DISCARD if all frames are: an intro/outro card, a title card, a chapter number, a "welcome to" screen, a video thumbnail, a talking head, a transition, a loading state, mostly blank, or just a logo.
When uncertain, DISCARD.

Return JSON with exactly these fields:
{
  "verdict": "keep" or "discard",
  "best_frame": 0, 1, or 2 (which frame is best; ignored if discard),
  "description": "one short sentence describing what is on screen in the best frame"
}"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["keep", "discard"]},
        "best_frame": {"type": "integer"},
        "description": {"type": "string"},
    },
    "required": ["verdict", "best_frame", "description"],
}


# --- image prep --------------------------------------------------------------


def _downscale_bytes(path: Path) -> bytes:
    """Load, downscale, re-encode as JPEG bytes. Ready for any VLM provider."""
    img = Image.open(path)
    if img.width > VLM_IMAGE_MAX_WIDTH:
        new_h = int(img.height * VLM_IMAGE_MAX_WIDTH / img.width)
        img = img.resize((VLM_IMAGE_MAX_WIDTH, new_h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# --- caching -----------------------------------------------------------------


def _cache_path(video_id: str) -> Path:
    p = CACHE_DIR / "verify" / f"{video_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_cache(video_id: str) -> dict:
    p = _cache_path(video_id)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(video_id: str, cache: dict) -> None:
    _cache_path(video_id).write_text(json.dumps(cache, indent=2), encoding="utf-8")


# --- verification ------------------------------------------------------------


def _verify_one(
    provider: VLMProvider,
    burst: FrameBurst,
) -> Screenshot | None:
    """Send 3 frames to the provider. Return Screenshot if kept, None if not."""
    images = [_downscale_bytes(f) for f in burst.frames]

    try:
        result = provider.classify_burst(images, PROMPT, RESPONSE_SCHEMA)
    except RuntimeError:
        raise  # daily-limit / auth errors propagate to caller
    except Exception as e:  # noqa: BLE001
        print(f"\n  [verify] {type(e).__name__}: {e}")
        return None

    if result.get("verdict") != "keep":
        return None

    idx = int(result.get("best_frame", 0))
    if not 0 <= idx < len(burst.frames):
        idx = 0

    return Screenshot(
        timestamp=burst.candidate.timestamp,
        original_llm_ts=burst.candidate.original_llm_ts,
        path=str(burst.frames[idx]),
        caption=str(result.get("description", ""))[:200],
        verified=True,
    )


def verify_all(
    bursts: list[FrameBurst],
    video_id: str,
    vlm_provider: VLMProvider | None = None,
) -> list[Screenshot]:
    """Verify every burst. Cache hits are free; misses call the provider."""
    if not bursts:
        return []

    if vlm_provider is None:
        vlm_provider = get_vlm_provider()

    print(f"[verify] using provider '{vlm_provider.name}'")

    cache = _load_cache(video_id)
    verified: list[Screenshot] = []

    def verify_or_cache(burst: FrameBurst) -> tuple[Screenshot | None, bool]:
        key = str(int(burst.candidate.timestamp))
        if key in cache:
            entry = cache[key]
            if entry.get("verdict") == "keep":
                idx = int(entry.get("best_frame", 0))
                if not 0 <= idx < len(burst.frames):
                    idx = 0
                shot = Screenshot(
                    timestamp=burst.candidate.timestamp,
                    original_llm_ts=burst.candidate.original_llm_ts,
                    path=str(burst.frames[idx]),
                    caption=entry.get("description", "")[:200],
                    verified=True,
                )
                return shot, True
            return None, True

        shot = _verify_one(vlm_provider, burst)
        cache[key] = {
            "verdict": "keep" if shot else "discard",
            "best_frame": (
                int(burst.frames.index(Path(shot.path))) if shot else 0
            ),
            "description": shot.caption if shot else "",
            "provider": vlm_provider.name,
        }
        return shot, False

    completed = 0
    cache_hits = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(verify_or_cache, b): b for b in bursts}
        for future in as_completed(futures):
            completed += 1
            burst = futures[future]
            try:
                shot, from_cache = future.result()
                if from_cache:
                    cache_hits += 1
                if shot:
                    tag = " (cached)" if from_cache else ""
                    print(f"[verify] {completed}/{len(bursts)} KEEP{tag}")
                    verified.append(shot)
                else:
                    print(f"[verify] {completed}/{len(bursts)} discard")
            except RuntimeError as e:
                print(f"[verify] ABORT: {e}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"[verify] {completed}/{len(bursts)} error: {type(e).__name__}: {e}")

    _save_cache(video_id, cache)
    print(f"[verify] {len(verified)} kept, {cache_hits} from cache, "
          f"{len(cache)} total cached")

    verified.sort(key=lambda s: s.timestamp)
    return verified