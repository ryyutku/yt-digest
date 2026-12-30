# src/yt_digest/download.py

"""Download audio and video from YouTube.

Audio and video are fetched as separate native streams, so nothing has to be
merged or converted and ffmpeg is not needed. Everything is cached by video ID;
a cached video needs no network access at all.
"""
from __future__ import annotations

import copy
import json
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from yt_digest import config
from yt_digest.history import cache_file, read_json, write_json
from yt_digest.models import VideoRef

# Called with 0.0-1.0 while downloading. Raising from it aborts the download.
DownloadHook = Callable[[float], None]

_YT_URL_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:[^#\s]*&)?v=|shorts/|embed/|live/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])"
)

_info_cache: dict[str, dict] = {}
_info_lock = threading.Lock()


def extract_video_id(url: str) -> str:
    match = _YT_URL_RE.search(url)
    if not match:
        raise ValueError(f"Could not extract video ID from URL: {url}")
    return match.group(1)


def _ydl(**opts):
    import yt_dlp

    return yt_dlp.YoutubeDL({
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": 30,
        "retries": 3,
        "concurrent_fragment_downloads": 4,
        "fixup": "never",
        **opts,
    })


def fetch_info(url: str) -> dict[str, Any]:
    """yt-dlp metadata, looked up once per video and shared by all downloads."""
    video_id = extract_video_id(url)
    with _info_lock:
        if video_id not in _info_cache:
            watch_url = f"https://www.youtube.com/watch?v={video_id}"
            with _ydl(skip_download=True) as ydl:
                info = ydl.extract_info(watch_url, download=False, process=False)
            _info_cache.clear()  # stream URLs expire; keep only the current video
            _info_cache[video_id] = info
            write_json(cache_file("meta", video_id), {"title": info.get("title")})
        return _info_cache[video_id]


def _fetch_title(url: str) -> str | None:
    """Title from disk, else YouTube's light oEmbed endpoint. Never raises."""
    video_id = extract_video_id(url)
    path = cache_file("meta", video_id)
    meta = read_json(path)
    if meta and meta.get("title"):
        return meta["title"]
    query = urllib.parse.urlencode(
        {"format": "json", "url": f"https://www.youtube.com/watch?v={video_id}"}
    )
    try:
        with urllib.request.urlopen(
            f"https://www.youtube.com/oembed?{query}", timeout=10
        ) as resp:
            title = json.load(resp).get("title")
    except (OSError, ValueError):
        return None
    if title:
        write_json(path, {"title": title})
    return title


def _cached(folder: Path, stem: str) -> Path | None:
    for path in sorted(folder.glob(f"{stem}.*")):
        if path.suffix not in (".part", ".ytdl", ".tmp") and path.stat().st_size > 0:
            return path
    return None


def _download(
    url: str, kind: str, stem: str, fmt: str, hook: DownloadHook | None
) -> tuple[VideoRef, Path]:
    video_id = extract_video_id(url)
    folder = Path(config.CACHE_DIR) / kind
    folder.mkdir(parents=True, exist_ok=True)

    path = _cached(folder, stem)
    if path is None:
        def on_progress(d: dict) -> None:
            if hook:
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                hook(min(d.get("downloaded_bytes", 0) / total, 1.0) if total else 0.0)

        opts = {
            "format": fmt,
            "outtmpl": str(folder / f"{stem}.%(ext)s"),
            "progress_hooks": [on_progress],
        }
        info = fetch_info(url)
        with _ydl(**opts) as ydl:
            ydl.process_ie_result(copy.deepcopy(info), download=True)
        path = _cached(folder, stem)
        if path is None:
            raise RuntimeError(f"Download finished but wrote no file for {stem}")
        print(f"[download] {path.name}  ({path.stat().st_size / 1e6:.0f} MB)")

    return VideoRef(video_id=video_id, url=url, title=_fetch_title(url)), path


def download_audio(url: str, hook: DownloadHook | None = None) -> tuple[VideoRef, Path]:
    """Download the best audio track in its native format. Cached."""
    return _download(
        url, "audio", extract_video_id(url), "ba[ext=m4a]/ba/b", hook
    )


def _video_format(max_height: int) -> str:
    # Video only: the audio track is downloaded separately.
    return (
        f"bv*[height<={max_height}][ext=mp4]/bv*[height<={max_height}]"
        f"/b[height<={max_height}]/bv*/b"
    )


def download_video_hires(
    url: str, max_height: int = 720, hook: DownloadHook | None = None
) -> tuple[VideoRef, Path]:
    """Download the video track used for scene detection and screenshots."""
    stem = f"{extract_video_id(url)}_{max_height}p"
    return _download(url, "video_hires", stem, _video_format(max_height), hook)


def download_video_lowres(url: str, max_height: int = 480) -> tuple[VideoRef, Path]:
    """Low-resolution copy. The pipeline no longer needs it; kept for library users."""
    stem = f"{extract_video_id(url)}_{max_height}p"
    return _download(url, "video_lowres", stem, _video_format(max_height), None)
