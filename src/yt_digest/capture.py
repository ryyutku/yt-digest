# src/yt_digest/capture.py

"""Extract multi-frame bursts at candidate timestamps.

Strategy depends on video length:
  - Short videos (<= 20 min): download full 720p once, extract frames via
    local ffmpeg seeks. One yt-dlp call, ~80 fast frame extractions.
  - Long videos (> 20 min): download per-candidate segments. More yt-dlp
    calls, but avoids pulling a multi-GB file for a 2-hour video.

Frames are persisted to CACHE_DIR/frames/{video_id}/. If a frame already
exists on disk, it's reused — re-runs skip re-extraction.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from yt_digest.align import AlignedCandidate
from yt_digest.config import CACHE_DIR
from yt_digest.download import download_video_hires

FULL_DOWNLOAD_THRESHOLD = 60 * 60  # seconds — 60 min
SEGMENT_BEFORE = 2.0
SEGMENT_AFTER = 10.0
FRAME_OFFSETS = (2.0, 4.0, 6.0)


@dataclass
class FrameBurst:
    candidate: AlignedCandidate
    frames: list[Path]


def _frame_paths(frames_dir: Path, candidate: AlignedCandidate) -> list[Path]:
    return [
        frames_dir / f"frame_{int(candidate.timestamp):05d}_{int(off)}.jpg"
        for off in FRAME_OFFSETS
    ]


def _extract_frame(video: Path, timestamp: float, out_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{timestamp}",
            "-i", str(video),
            "-frames:v", "1",
            "-q:v", "2",
            str(out_path),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg wrote empty frame at {timestamp}s")


def _burst_from_full_video(
    video: Path, candidate: AlignedCandidate, frames_dir: Path
) -> FrameBurst:
    paths = _frame_paths(frames_dir, candidate)
    if all(p.exists() and p.stat().st_size > 0 for p in paths):
        return FrameBurst(candidate, paths)  # cache hit

    for offset, out_path in zip(FRAME_OFFSETS, paths):
        _extract_frame(video, candidate.timestamp + offset, out_path)
    return FrameBurst(candidate, paths)


def _download_segment(url: str, start: float, end: float, out_base: Path) -> Path:
    fmt = "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b"
    ydl_opts = {
        "format": fmt,
        "outtmpl": str(out_base) + ".%(ext)s",
        "download_ranges": download_range_func(None, [(start, end)]),
        # force_keyframes_at_cuts removed — it downloads extra data and slows
        # each segment down significantly without improving our frame quality
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    matches = list(out_base.parent.glob(out_base.name + ".*"))
    if not matches:
        raise RuntimeError(f"Segment download wrote no file at {out_base}")
    return matches[0]


def _burst_from_segment(
    url: str, candidate: AlignedCandidate, frames_dir: Path
) -> FrameBurst:
    paths = _frame_paths(frames_dir, candidate)
    if all(p.exists() and p.stat().st_size > 0 for p in paths):
        return FrameBurst(candidate, paths)  # cache hit

    tmp_dir = Path(tempfile.mkdtemp(prefix="yt_digest_seg_"))
    try:
        seg_start = max(0, candidate.timestamp - SEGMENT_BEFORE)
        seg_end = candidate.timestamp + SEGMENT_AFTER
        seg_base = tmp_dir / f"seg_{int(candidate.timestamp)}"
        segment = _download_segment(url, seg_start, seg_end, seg_base)

        for offset, out_path in zip(FRAME_OFFSETS, paths):
            frame_ts = candidate.timestamp + offset - seg_start
            _extract_frame(segment, frame_ts, out_path)
        return FrameBurst(candidate, paths)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def capture_all(
    url: str,
    video_id: str,
    candidates: list[AlignedCandidate],
    duration: float,
) -> list[FrameBurst]:
    """Extract frame bursts for every candidate."""
    frames_dir = CACHE_DIR / "frames" / video_id
    frames_dir.mkdir(parents=True, exist_ok=True)

    use_full = duration <= FULL_DOWNLOAD_THRESHOLD
    mode = f"full download (video is {duration/60:.0f} min)" if use_full else "segment download"

    print(f"[capture] mode: {mode}")
    print(f"[capture] {len(candidates)} candidates")

    full_video: Path | None = None
    if use_full:
        print("[capture] downloading full 720p video (one-time)...")
        _, full_video = download_video_hires(url)

    bursts: list[FrameBurst] = []
    # Skip candidates that are too close to the end of the video.
    # Frame offsets go up to +6s, so anything within ~10s of end will fail.
    safe_cutoff = max(0.0, duration - 10.0)
    candidates = [c for c in candidates if c.timestamp < safe_cutoff]
    if not candidates:
        print("[capture] no candidates within safe timestamp range")
        return []

    for i, cand in enumerate(candidates, 1):
        print(f"[capture] {i}/{len(candidates)} at {cand.timestamp:.0f}s ...", end=" ", flush=True)
        try:
            if use_full and full_video is not None:
                burst = _burst_from_full_video(full_video, cand, frames_dir)
            else:
                burst = _burst_from_segment(url, cand, frames_dir)
            bursts.append(burst)
            print("ok")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {type(e).__name__}: {e}")

    return bursts