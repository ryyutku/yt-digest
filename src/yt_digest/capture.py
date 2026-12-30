# src/yt_digest/capture.py

"""Extract frames at candidate timestamps and drop the ones not worth checking.

The spoken cue usually comes a few seconds before the visual, so three frames
are read per candidate and the most detailed one is kept as `best`. Blank and
near-identical pictures are removed here, before any vision model sees them.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from yt_digest import config
from yt_digest.align import AlignedCandidate
from yt_digest.download import download_video_hires

FRAME_OFFSETS = (2.0, 4.0, 6.0)
_WORKERS = 4
_BLANK_STD = 6.0  # grey-level spread below this is an empty screen
_SAME_CELLS = 0.005  # fraction of a 48x27 thumbnail that may differ


@dataclass
class FrameBurst:
    candidate: AlignedCandidate
    frames: list[Path]
    best: int = 0  # index of the most detailed frame


def _frame_paths(frames_dir: Path, candidate: AlignedCandidate) -> list[Path]:
    return [
        frames_dir / f"frame_{int(candidate.timestamp):05d}_{int(off)}.jpg"
        for off in FRAME_OFFSETS
    ]


def _extract(
    video: Path,
    candidates: list[AlignedCandidate],
    frames_dir: Path,
    check: Callable[[], None] | None,
) -> list[FrameBurst]:
    """Read frames for a time-ordered slice of candidates with one decoder."""
    import av

    bursts: list[FrameBurst] = []
    container = None
    try:
        for cand in candidates:
            if check:
                check()
            paths = _frame_paths(frames_dir, cand)
            if not all(p.exists() and p.stat().st_size > 0 for p in paths):
                if container is None:
                    container = av.open(str(video))
                    container.streams.video[0].thread_type = "AUTO"
                stream = container.streams.video[0]
                pending = list(zip(FRAME_OFFSETS, paths))
                first = cand.timestamp + FRAME_OFFSETS[0]
                container.seek(int(first / stream.time_base), stream=stream)
                for frame in container.decode(stream):
                    while pending and (frame.time or 0) >= cand.timestamp + pending[0][0]:
                        frame.to_image().save(pending.pop(0)[1], quality=90)
                    if not pending:
                        break
                if pending:
                    continue  # ran past the end of the video
            bursts.append(FrameBurst(cand, paths))
    finally:
        if container is not None:
            container.close()
    return bursts


def _filter(bursts: list[FrameBurst]) -> list[FrameBurst]:
    """Pick each burst's best frame; drop blank and repeated pictures."""
    import numpy as np
    from PIL import Image

    kept: list[FrameBurst] = []
    seen: list = []
    for burst in bursts:
        scores = []
        for path in burst.frames:
            with Image.open(path) as img:
                grey = np.asarray(img.convert("L").resize((320, 180)), dtype=np.int16)
            detail = np.abs(np.diff(grey, axis=1)).mean() + np.abs(np.diff(grey, axis=0)).mean()
            scores.append((float(detail), float(grey.std())))
        burst.best = max(range(len(scores)), key=lambda i: scores[i][0])
        if scores[burst.best][1] < _BLANK_STD:
            continue
        with Image.open(burst.frames[burst.best]) as img:
            thumb = np.asarray(img.convert("L").resize((48, 27)), dtype=np.int16)
        if any((np.abs(thumb - other) > 12).mean() < _SAME_CELLS for other in seen):
            continue
        seen.append(thumb)
        kept.append(burst)
    return kept


def _limit(bursts: list[FrameBurst], limit: int) -> list[FrameBurst]:
    """Keep moments the LLM pointed at first, then spread the rest over time."""
    if limit <= 0 or len(bursts) <= limit:
        return bursts
    named = [b for b in bursts if b.candidate.original_llm_ts is not None]
    others = sorted(
        (b for b in bursts if b.candidate.original_llm_ts is None),
        key=lambda b: b.candidate.timestamp,
    )

    def spread(items: list[FrameBurst], n: int) -> list[FrameBurst]:
        return [items[i * len(items) // n] for i in range(n)] if n > 0 else []

    if len(named) >= limit:
        return spread(sorted(named, key=lambda b: b.candidate.timestamp), limit)
    return named + spread(others, limit - len(named))


def capture_all(
    url: str,
    video_id: str,
    candidates: list[AlignedCandidate],
    duration: float,
    video_path: Path | None = None,
    check: Callable[[], None] | None = None,
) -> list[FrameBurst]:
    """Extract frames for every candidate and return those worth verifying."""
    # Frames are read up to 6s after a candidate, so skip the very end.
    usable = [c for c in candidates if c.timestamp < max(0.0, duration - 10.0)]
    if not usable:
        print("[capture] no candidates within safe timestamp range")
        return []

    if video_path is None:
        _, video_path = download_video_hires(url)
    frames_dir = Path(config.CACHE_DIR) / "frames" / video_id
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Two candidates in the same second share frame files; keep the first,
    # which is the higher-confidence one.
    unique: dict[int, AlignedCandidate] = {}
    for cand in usable:
        unique.setdefault(int(cand.timestamp), cand)
    ordered = [unique[k] for k in sorted(unique)]

    size = -(-len(ordered) // _WORKERS)
    slices = [ordered[i:i + size] for i in range(0, len(ordered), size)]
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        parts = list(pool.map(
            lambda part: _extract(video_path, part, frames_dir, check), slices
        ))

    # Back to confidence order, so a repeat never displaces an LLM moment.
    rank = {id(c): i for i, c in enumerate(usable)}
    bursts = sorted((b for p in parts for b in p), key=lambda b: rank[id(b.candidate)])
    distinct = _filter(bursts)
    chosen = _limit(distinct, config.MAX_FRAME_CHECKS)
    print(
        f"[capture] {len(candidates)} candidates -> {len(distinct)} distinct "
        f"-> {len(chosen)} to check"
    )
    return chosen
