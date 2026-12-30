# tests/smoke_analyze.py

"""Smoke test: URL → audio → transcript → analysis. Run with:
    python tests/smoke_analyze.py <youtube_url>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.analyze import analyze
from yt_digest.download import download_audio
from yt_digest.transcribe import transcribe


def main(url: str) -> None:
    ref, audio_path = download_audio(url)
    print(f"Video: {ref.title}")

    t0 = time.time()
    transcript = transcribe(audio_path)
    print(f"[transcribe] {time.time() - t0:.1f}s  ({len(transcript.segments)} segments)")

    t0 = time.time()
    analysis = analyze(transcript)
    print(f"[analyze]    {time.time() - t0:.1f}s")

    print(f"\n{'=' * 60}")
    print("THEMES")
    print(f"{'=' * 60}")
    for t in analysis.themes:
        print(f"  • {t}")

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(analysis.summary)

    print(f"\n{'=' * 60}")
    print(f"KEY MOMENTS ({len(analysis.key_moments)})")
    print(f"{'=' * 60}")
    for i, m in enumerate(analysis.key_moments, 1):
        mins, secs = divmod(int(m.timestamp), 60)
        print(f"{i:2}. [{mins:02d}:{secs:02d}] {m.title}")
        print(f"     {m.reason}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_analyze.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])