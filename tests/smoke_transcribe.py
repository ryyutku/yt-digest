# tests/smoke_transcribe.py

"""Smoke test: URL → audio → transcript. Run with:
    python tests/smoke_transcribe.py <youtube_url>
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.download import download_audio
from yt_digest.transcribe import transcribe


def main(url: str) -> None:
    print(f"URL: {url}")

    t0 = time.time()
    ref, audio_path = download_audio(url)
    print(f"[download] {time.time() - t0:.1f}s  →  {audio_path}")
    print(f"[download] title: {ref.title}")

    t0 = time.time()
    transcript = transcribe(audio_path, progress_callback=lambda f: print(f"  {f*100:5.1f}%", end="\r"))
    print()  # newline after progress
    elapsed = time.time() - t0

    print(f"[transcribe] {elapsed:.1f}s")
    print(f"[transcribe] language={transcript.language}, "
          f"duration={transcript.duration:.1f}s, "
          f"segments={len(transcript.segments)}")
    print(f"[transcribe] RTF={transcript.duration / elapsed:.1f}x")

    print("\n--- First 3 segments ---")
    for seg in transcript.segments[:3]:
        print(f"[{seg.start:7.2f}–{seg.end:7.2f}] {seg.text}")

    print("\n--- Transcript as text (first 400 chars) ---")
    print(transcript.as_text()[:400] + "...")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_transcribe.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])


"""
python tests/smoke_transcribe.py "https://www.youtube.com/watch?v=b9RgHa1CnH4"
"""