# tests/smoke_signals.py

"""Smoke test: URL → 480p video → scene detection stats.

Run with:
    python tests/smoke_signals.py <youtube_url>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.download import download_video_lowres
from yt_digest.models import format_ts
from yt_digest.signals import detect_scenes


def main(url: str) -> None:
    ref, video_path = download_video_lowres(url)
    print(f"Title: {ref.title}")
    print(f"File:  {video_path}  ({video_path.stat().st_size / 1e6:.0f} MB)")

    stats = detect_scenes(video_path, threshold=0.35)

    print(f"\n{'=' * 60}")
    print("SCENE STATS")
    print(f"{'=' * 60}")
    print(f"  Duration:       {format_ts(stats.duration)}  ({stats.duration:.0f}s)")
    print(f"  Threshold:      {stats.threshold}")
    print(f"  Scene changes:  {stats.count}")
    print(f"  Density:        {stats.per_minute:.1f} per minute")
    print(f"  Median gap:     {stats.median_gap:.1f}s between changes")

    print(f"\nFirst 20 scene-change timestamps:")
    for i, ts in enumerate(stats.timestamps[:20], 1):
        print(f"  {i:3}. [{format_ts(ts)}]  ({ts:.2f}s)")

    if len(stats.timestamps) > 20:
        print(f"  ... and {len(stats.timestamps) - 20} more")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_signals.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])