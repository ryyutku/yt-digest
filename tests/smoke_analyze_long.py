# tests/smoke_analyze_long.py

"""Smoke test: simulate a long transcript to exercise the chunked path.

The real transcript from any video is repeated N times to exceed the chunking
threshold. Timestamps are shifted per repetition so the chunk splitter works
on realistic data. Real LLM calls still happen — this costs actual quota,
roughly 4-5 calls (~30k tokens on Groq free tier).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.analyze import MAX_SINGLE_CALL_CHARS, analyze
from yt_digest.download import download_audio
from yt_digest.models import Transcript, TranscriptSegment
from yt_digest.transcribe import transcribe


REPEATS = 4  # enough to exceed 100k chars on a 9-min video


def main(url: str) -> None:
    _, audio = download_audio(url)
    base = transcribe(audio)

    # Build synthetic long transcript by repeating segments with shifted timestamps
    segments: list[TranscriptSegment] = []
    offset = 0.0
    for _ in range(REPEATS):
        for s in base.segments:
            segments.append(
                TranscriptSegment(
                    start=s.start + offset,
                    end=s.end + offset,
                    text=s.text,
                )
            )
        offset += base.duration

    synthetic = Transcript(
        segments=segments,
        language=base.language,
        duration=offset,
    )

    text_len = len(synthetic.as_text(with_timestamps=True))
    print(f"[test] base transcript: {len(base.as_text()):,} chars")
    print(f"[test] synthetic:       {text_len:,} chars ({REPEATS}x)")
    print(f"[test] threshold:       {MAX_SINGLE_CALL_CHARS:,} chars")
    print(f"[test] will chunk?      {text_len > MAX_SINGLE_CALL_CHARS}")

    analysis = analyze(synthetic)

    print(f"\n[test] summary length:  {len(analysis.summary):,} chars")
    print(f"[test] themes:          {len(analysis.themes)}")
    print(f"[test] key moments:     {len(analysis.key_moments)}")
    print(f"[test] image markers:   {analysis.summary.count('[[IMAGE:')}")

    print(f"\n{'=' * 60}")
    print("SUMMARY (first 800 chars)")
    print(f"{'=' * 60}")
    print(analysis.summary[:800])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_analyze_long.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])