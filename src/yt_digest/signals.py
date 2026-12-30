# src/yt_digest/signals.py

"""Find visual changes in a video without any LLM or VLM calls.

Only keyframes are decoded. Encoders place one at every hard cut and every few
seconds otherwise, so this finds the same scenes as decoding every frame at a
small fraction of the cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Fraction of the picture that must change to count as a new scene.
# Lower = catches scrolls and small output changes. Higher = only full cuts.
DEFAULT_THRESHOLD = 0.20

_PIXEL_DELTA = 25  # grey-level change (0-255) for a pixel to count as changed
_MAX_KEYFRAME_GAP = 12.0  # sparser keyframes than this: sample frames instead
_SAMPLE_INTERVAL = 2.0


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
        gaps = sorted(b - a for a, b in zip(self.timestamps, self.timestamps[1:]))
        return gaps[len(gaps) // 2]


def _scan(
    video_path: Path,
    threshold: float,
    keyframes_only: bool,
    check: Callable[[], None] | None,
) -> tuple[list[float], float, int]:
    import av
    import numpy as np

    scenes: list[float] = []
    previous = None
    sampled = 0
    next_ts = 0.0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        duration = float(container.duration or 0) / av.time_base
        for frame in container.decode(stream):
            if check:
                check()
            ts = frame.time or 0.0
            if ts < next_ts:
                continue
            next_ts = ts if keyframes_only else ts + _SAMPLE_INTERVAL
            sampled += 1
            grey = frame.reformat(width=160, height=90, format="gray").to_ndarray()
            grey = grey.astype(np.int16)
            if previous is not None:
                changed = float((np.abs(grey - previous) > _PIXEL_DELTA).mean())
                if changed > threshold:
                    scenes.append(ts)
            previous = grey
    return scenes, duration, sampled


def detect_scenes(
    video_path: Path,
    threshold: float = DEFAULT_THRESHOLD,
    check: Callable[[], None] | None = None,
) -> SceneStats:
    """Return timestamps where the picture changed noticeably.

    `check` is called between frames; raising from it aborts the scan.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    scenes, duration, sampled = _scan(video_path, threshold, True, check)
    if duration > _MAX_KEYFRAME_GAP and duration / max(sampled, 1) > _MAX_KEYFRAME_GAP:
        scenes, duration, sampled = _scan(video_path, threshold, False, check)

    stats = SceneStats(timestamps=scenes, duration=duration, threshold=threshold)
    print(
        f"[signals] {stats.count} scenes in {duration:.0f}s "
        f"({stats.per_minute:.1f}/min, median gap {stats.median_gap:.1f}s)"
    )
    return stats
