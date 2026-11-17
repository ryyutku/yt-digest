# src/yt_digest/align.py

"""Align LLM-proposed visual moments with measured scene changes.

Also adds uniform samples in large gaps where neither the LLM nor scene
detection found candidates — catches silent code demos that would otherwise
be missed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from yt_digest.models import KeyMoment
from yt_digest.signals import SceneStats

Confidence = Literal["high", "medium", "low"]


@dataclass
class AlignedCandidate:
    """A candidate visual moment after alignment."""

    source: Literal["llm+scene", "llm", "scene", "uniform"]
    timestamp: float
    original_llm_ts: float | None = None
    scene_delta: float | None = None
    title: str = ""
    reason: str = ""
    cue_strength: str = ""
    confidence: Confidence = "medium"


@dataclass
class AlignmentResult:
    high: list[AlignedCandidate] = field(default_factory=list)
    medium: list[AlignedCandidate] = field(default_factory=list)
    low: list[AlignedCandidate] = field(default_factory=list)

    @property
    def all_candidates(self) -> list[AlignedCandidate]:
        return self.high + self.medium + self.low


def align(
    key_moments: list[KeyMoment],
    scene_stats: SceneStats,
    *,
    snap_tolerance: float = 10.0,
    uniform_interval: float | None = 60.0,
    uniform_min_gap: float = 45.0,
) -> AlignmentResult:
    """Join LLM candidates with scene-change timestamps.

    Args:
        key_moments: uncapped list from the LLM, with cue_strength set
        scene_stats: output from detect_scenes
        snap_tolerance: max seconds to move an LLM timestamp to snap to a
            scene change
        uniform_interval: if set, fill gaps larger than uniform_min_gap with
            candidates every uniform_interval seconds. Set to None to disable.
        uniform_min_gap: minimum gap size before uniform sampling kicks in
    """
    scene_times = list(scene_stats.timestamps)
    claimed = [False] * len(scene_times)

    result = AlignmentResult()
    sorted_moments = sorted(key_moments, key=lambda m: m.timestamp)

    # --- Pass 1: match LLM candidates to scene changes ---
    for moment in sorted_moments:
        best_idx: int | None = None
        best_delta = float("inf")
        for idx, scene_ts in enumerate(scene_times):
            if claimed[idx]:
                continue
            delta = abs(moment.timestamp - scene_ts)
            if delta < best_delta:
                best_delta = delta
                best_idx = idx

        if best_idx is not None and best_delta <= snap_tolerance:
            claimed[best_idx] = True
            result.high.append(
                AlignedCandidate(
                    source="llm+scene",
                    timestamp=scene_times[best_idx],
                    original_llm_ts=moment.timestamp,
                    scene_delta=moment.timestamp - scene_times[best_idx],
                    title=moment.title,
                    reason=moment.reason,
                    cue_strength=moment.cue_strength,
                    confidence="high",
                )
            )
        elif moment.cue_strength == "strong":
            result.medium.append(
                AlignedCandidate(
                    source="llm",
                    timestamp=moment.timestamp,
                    original_llm_ts=moment.timestamp,
                    title=moment.title,
                    reason=moment.reason,
                    cue_strength=moment.cue_strength,
                    confidence="medium",
                )
            )
        else:
            result.low.append(
                AlignedCandidate(
                    source="llm",
                    timestamp=moment.timestamp,
                    original_llm_ts=moment.timestamp,
                    title=moment.title,
                    reason=moment.reason,
                    cue_strength=moment.cue_strength,
                    confidence="low",
                )
            )

    # --- Pass 2: unclaimed scene changes = silent visual demos ---
    for idx, scene_ts in enumerate(scene_times):
        if claimed[idx]:
            continue
        result.medium.append(
            AlignedCandidate(
                source="scene",
                timestamp=scene_ts,
                title="",
                reason="Scene change with no verbal cue (silent demo)",
                cue_strength="",
                confidence="medium",
            )
        )

    # --- Pass 3: uniform sampling in large gaps ---
    if uniform_interval and uniform_interval > 0:
        _add_uniform_samples(
            result, scene_stats.duration, uniform_interval, uniform_min_gap
        )

    for tier in (result.high, result.medium, result.low):
        tier.sort(key=lambda c: c.timestamp)

    return result


def _add_uniform_samples(
    result: AlignmentResult,
    duration: float,
    interval: float,
    min_gap: float,
) -> None:
    """Add candidates every `interval` seconds in gaps larger than `min_gap`."""
    existing = sorted(c.timestamp for c in result.all_candidates)
    if duration <= 0:
        return

    new_ts: list[float] = []

    # Head gap (start of video to first candidate)
    if existing:
        first = existing[0]
        if first > min_gap:
            t = interval / 2
            while t < first - 5.0:
                new_ts.append(t)
                t += interval
    else:
        # No candidates at all — sample uniformly
        t = interval / 2
        while t < duration - 5.0:
            new_ts.append(t)
            t += interval

    # Interior gaps
    prev = 0.0
    for ts in existing:
        if ts - prev > min_gap:
            t = prev + interval
            while t < ts - interval / 2:
                new_ts.append(t)
                t += interval
        prev = ts

    # Tail gap (last candidate to end of video)
    if duration - prev > min_gap:
        t = prev + interval
        while t < duration - 5.0:
            new_ts.append(t)
            t += interval

    for ts in new_ts:
        result.medium.append(
            AlignedCandidate(
                source="uniform",
                timestamp=ts,
                title="",
                reason="Uniform sample in uncovered gap",
                cue_strength="",
                confidence="medium",
            )
        )

    if new_ts:
        print(f"[align] added {len(new_ts)} uniform samples in uncovered gaps")