# src/yt_digest/download.py

"""Download audio and video from YouTube.

Two download modes:
  - download_audio:     m4a only, for Whisper transcription (~25 MB / 2h)
  - download_video_lowres: full video at <=480p, for scene detection (~400-900 MB / 2h)

Both cache by video ID. Re-running with the same URL skips the download.
"""
from __future__ import annotations

import re
from pathlib import Path

import yt_dlp

from yt_digest.config import CACHE_DIR
from yt_digest.models import VideoRef

_YT_URL_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|shorts/|embed/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})"
)


def extract_video_id(url: str) -> str:
    match = _YT_URL_RE.search(url)
    if not match:
        raise ValueError(f"Could not extract video ID from URL: {url}")
    return match.group(1)


def _fetch_title(url: str) -> str | None:
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return info.get("title")


# --- audio (for transcription) -------------------------------------------------


def download_audio(url: str) -> tuple[VideoRef, Path]:
    """Download the best audio track as .m4a. Cached."""
    video_id = extract_video_id(url)
    cache_dir = CACHE_DIR / "audio"
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_path = cache_dir / f"{video_id}.m4a"

    if audio_path.exists() and audio_path.stat().st_size > 0:
        return VideoRef(video_id=video_id, url=url, title=_fetch_title(url)), audio_path

    ydl_opts = {
        "format": "m4a/bestaudio/best",
        "outtmpl": str(cache_dir / "%(id)s.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "m4a"}],
        "quiet": True,
        "no_warnings": True,
        "concurrent_fragment_downloads": 4,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    if not audio_path.exists():
        raise RuntimeError(
            f"Audio download finished but {audio_path} not found. "
            "Check that ffmpeg is on PATH."
        )
    return VideoRef(video_id=video_id, url=url, title=info.get("title")), audio_path


# --- low-res video (for scene detection) ---------------------------------------


def download_video_lowres(
    url: str, max_height: int = 480
) -> tuple[VideoRef, Path]:
    """Download the full video at <=max_height for scene detection.

    480p is deliberate: scene detection compares pixel-level differences between
    frames, not text legibility. Quality only matters for the final screenshots,
    which use a separate segment download at higher resolution.
    """
    video_id = extract_video_id(url)
    cache_dir = CACHE_DIR / "video_lowres"
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_path = cache_dir / f"{video_id}_{max_height}p.mp4"

    if video_path.exists() and video_path.stat().st_size > 0:
        return VideoRef(video_id=video_id, url=url, title=_fetch_title(url)), video_path

    # Prefer best video <=max_height + best audio; fall back to any combined
    # format <=max_height; final fallback to any best (some videos have no low
    # resolutions available).
    fmt = (
        f"bv*[height<={max_height}]+ba"
        f"/b[height<={max_height}]"
        f"/bv*+ba/b"
    )

    ydl_opts = {
        "format": fmt,
        "outtmpl": str(cache_dir / f"{video_id}_%(height)sp.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "concurrent_fragment_downloads": 4,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # yt-dlp's %(height)s may not survive if the chosen format had unknown height,
    # so also glob for whatever it actually wrote.
    candidates = sorted(cache_dir.glob(f"{video_id}_*.mp4"))
    if not candidates:
        candidates = sorted(cache_dir.glob(f"{video_id}_*"))
    if not candidates:
        raise RuntimeError(
            f"Video download finished but no file matching {video_id}_* found "
            f"in {cache_dir}."
        )

    actual = candidates[0]
    if actual != video_path:
        # Rename to the predictable name so cache hits work next time
        actual.rename(video_path)

    size_mb = video_path.stat().st_size / 1e6
    print(f"[download] {video_path.name}  ({size_mb:.0f} MB)")
    return VideoRef(video_id=video_id, url=url, title=info.get("title")), video_path

def download_video_hires(url: str, max_height: int = 720) -> tuple[VideoRef, Path]:
    """Download the full video at max_height for local frame extraction.

    Intended for short videos where downloading the whole thing is cheaper than
    many segment requests. Uses the same caching pattern as download_video_lowres.
    """
    video_id = extract_video_id(url)
    cache_dir = CACHE_DIR / "video_hires"
    cache_dir.mkdir(parents=True, exist_ok=True)
    video_path = cache_dir / f"{video_id}_{max_height}p.mp4"

    if video_path.exists() and video_path.stat().st_size > 0:
        return VideoRef(video_id=video_id, url=url, title=_fetch_title(url)), video_path

    fmt = (
        f"bv*[height<={max_height}]+ba"
        f"/b[height<={max_height}]"
        f"/bv*+ba/b"
    )
    ydl_opts = {
        "format": fmt,
        "outtmpl": str(cache_dir / f"{video_id}_%(height)sp.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
        "noplaylist": True,
        "concurrent_fragment_downloads": 4,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    candidates = sorted(cache_dir.glob(f"{video_id}_*.mp4"))
    if not candidates:
        candidates = sorted(cache_dir.glob(f"{video_id}_*"))
    if not candidates:
        raise RuntimeError(f"No file written for {video_id} in {cache_dir}")

    actual = candidates[0]
    if actual != video_path:
        actual.rename(video_path)

    size_mb = video_path.stat().st_size / 1e6
    print(f"[download] {video_path.name}  ({size_mb:.0f} MB)")
    return VideoRef(video_id=video_id, url=url, title=info.get("title")), video_path