# tests/smoke_align.py

"""Smoke test: URL → transcript → LLM candidates → scene alignment.

Run with:
    python tests/smoke_align.py <youtube_url>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.align import align
from yt_digest.analyze import analyze
from yt_digest.download import download_audio, download_video_lowres
from yt_digest.models import format_ts
from yt_digest.signals import detect_scenes
from yt_digest.transcribe import transcribe


def _fmt(c) -> str:
    delta = ""
    if c.scene_delta is not None:
        delta = f"  (snapped {c.scene_delta:+.1f}s)"
    title = c.title or "(no title)"
    return f"[{format_ts(c.timestamp)}] {title}{delta}"


def main(url: str) -> None:
    # Audio + transcript
    _, audio_path = download_audio(url)
    transcript = transcribe(audio_path)
    print(f"[transcribe] {len(transcript.segments)} segments")

    # Low-res video + scene detection
    _, video_path = download_video_lowres(url)
    stats = detect_scenes(video_path)
    print(f"[signals] {stats.count} scene changes")

    # LLM analysis (uncapped candidates)
    analysis = analyze(transcript)
    print(f"[analyze] {len(analysis.key_moments)} LLM candidates")
    print(f"[analyze] summary length: {len(analysis.summary)} chars")

    # Alignment
    aligned = align(analysis.key_moments, stats)

    print(f"\n{'=' * 70}")
    print(f"ALIGNMENT RESULT")
    print(f"{'=' * 70}")
    print(f"  HIGH   ({len(aligned.high):2}):  LLM cue + scene change within 10s")
    print(f"  MEDIUM ({len(aligned.medium):2}):  strong cue w/o scene, OR silent scene change")
    print(f"  LOW    ({len(aligned.low):2}):  weak cue without scene support")
    print(f"  ---")
    print(f"  Will capture: {len(aligned.high) + len(aligned.medium)} candidates "
          f"(high + medium), VLM will filter")

    print(f"\n{'=' * 70}")
    print(f"HIGH CONFIDENCE ({len(aligned.high)})")
    print(f"{'=' * 70}")
    for c in aligned.high:
        print(_fmt(c))
        print(f"     {c.reason[:100]}")

    print(f"\n{'=' * 70}")
    print(f"MEDIUM CONFIDENCE ({len(aligned.medium)})")
    print(f"{'=' * 70}")
    for c in aligned.medium:
        marker = "[scene]" if c.source == "scene" else "[llm]  "
        print(f"{marker} {_fmt(c)}")

    print(f"\n{'=' * 70}")
    print(f"LOW CONFIDENCE — will be DROPPED ({len(aligned.low)})")
    print(f"{'=' * 70}")
    for c in aligned.low[:10]:
        print(_fmt(c))
    if len(aligned.low) > 10:
        print(f"  ... and {len(aligned.low) - 10} more")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_align.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])