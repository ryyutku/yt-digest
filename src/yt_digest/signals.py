# src/yt_digest/signals.py

"""Extract visual signals from a video without any LLM or VLM calls.

Scene detection only: ffmpeg finds timestamps where the visual frame changed
significantly. Threshold 0.20 is tuned for code tutorials where scrolling,
output rendering, and cell execution produce moderate pixel changes that a
higher threshold (0.35+) would miss.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_PTS_RE = re.compile(r"pts_time:([0-9.]+)")

# Lower = catches more changes (scrolls, output rendering, cursor jumps)
# Higher = only full-screen transitions (slide→code, code→chart)
DEFAULT_THRESHOLD = 0.20


@dataclass
class SceneStats:
    """Result of running scene detection on a video."""

    timestamps: list[float] = field(default_factory=list)
    duration: float = 0.0
    threshold: float = DEFAULT_THRESHOLD

    @property
    def count(self) -> int:
        return len(self.timestamps)

    @property
    def per_minute(self) -> float:
        if self.duration <= 0:
            return 0.0
        return self.count / (self.duration / 60)

    @property
    def median_gap(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        gaps = sorted(
            b - a for a, b in zip(self.timestamps, self.timestamps[1:])
        )
        mid = len(gaps) // 2
        return gaps[mid]


def _probe_duration(video_path: Path) -> float:
    """Get video duration via ffprobe. Returns 0 on failure."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return float(result.stdout.strip())
    except (ValueError, subprocess.SubprocessError, FileNotFoundError):
        return 0.0


def detect_scenes(
    video_path: Path, threshold: float = DEFAULT_THRESHOLD
) -> SceneStats:
    """Run ffmpeg scene detection on a video file.

    Args:
        video_path: path to the low-res video file
        threshold: 0.0-1.0. Lower catches more subtle changes (scrolling,
            output rendering). 0.20 is tuned for code tutorials. Raise to
            0.30-0.35 for slide decks where every slide is a big change.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(video_path),
        "-an",
        "-vf", f"scale=iw/2:ih/2,select='gt(scene,{threshold})',showinfo",
        "-f", "null",
        "-",
    ]

    print(f"[signals] Running scene detection (threshold={threshold})...")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it and try again."
        ) from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Scene detection timed out after 600s on {video_path.name}."
        ) from None

    timestamps = sorted(float(m) for m in _PTS_RE.findall(result.stderr))
    duration = _probe_duration(video_path)

    stats = SceneStats(
        timestamps=timestamps,
        duration=duration,
        threshold=threshold,
    )

    print(
        f"[signals] {stats.count} scenes in {duration:.0f}s "
        f"({stats.per_minute:.1f}/min, median gap {stats.median_gap:.1f}s)"
    )

    if stats.count < 3:
        print(
            "[signals] WARNING: fewer than 3 scene changes detected. "
            "This video is likely a static talking-head shot."
        )

    return stats