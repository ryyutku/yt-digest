"""Smoke test: URL → DigestResult → .docx + .pdf file.

Run with:
    python tests/smoke_document.py <youtube_url>
"""
import sys
from pathlib import Path

# Force Python to forget any cached yt_digest modules from earlier runs
for _mod in list(sys.modules):
    if _mod == "yt_digest" or _mod.startswith("yt_digest."):
        del sys.modules[_mod]

# Ensure the src/ directory takes priority over any installed copy
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from yt_digest.pipeline import run


def main(url: str) -> None:
    def on_progress(stage: str, frac: float) -> None:
        bar_len = 30
        filled = int(bar_len * frac)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  [{bar}] {frac * 100:5.1f}%  {stage}")

    import time
    t0 = time.time()
    result, output_path = run(url, progress_callback=on_progress)
    elapsed = time.time() - t0

    print(f"\n[total] {elapsed:.1f}s")
    print(f"[total] {len(result.transcript.segments)} segments, "
          f"{len(result.analysis.themes)} themes, "
          f"{len(result.analysis.key_moments)} key moments, "
          f"{len(result.screenshots)} screenshots")
    print(f"[output] {output_path.resolve()}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python tests/smoke_document.py <youtube_url>")
        sys.exit(1)
    main(sys.argv[1])