"""Smoke test: extract a frame at a timestamp, ask VLM what's in it.

Uses JSON-constrained output so the model cannot echo templates.

Run with:
    python tests/smoke_vlm.py <video_file> <timestamp_seconds>
"""
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import ollama

VLM_MODEL = "qwen2.5vl:3b"

PROMPT = """Look at this image from a technical video. Decide whether it contains meaningful visual content worth saving into a study document.

Say "keep" if the image shows: code, a chart, a diagram, a slide with text, a whiteboard, a terminal, a table, or a math formula.

Say "discard" if the image is: an intro/outro card, a title screen, a talking head, a transition, a loading state, mostly blank, or just a logo.

When uncertain, say "discard"."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["keep", "discard"]},
        "description": {"type": "string"},
    },
    "required": ["verdict", "description"],
}


def extract_frame(video_path: Path, timestamp: float) -> Path:
    tmp = Path(tempfile.mktemp(suffix=".jpg"))
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{timestamp}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(tmp),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    if not tmp.exists():
        raise RuntimeError(f"ffmpeg failed at {timestamp}s")
    return tmp


def classify(image_path: Path) -> dict:
    """Send image to VLM. Returns {'verdict': ..., 'description': ...}."""
    with open(image_path, "rb") as f:
        image_bytes = base64.b64encode(f.read()).decode()

    response = ollama.chat(
        model=VLM_MODEL,
        messages=[{
            "role": "user",
            "content": PROMPT,
            "images": [image_bytes],
        }],
        format=RESPONSE_SCHEMA,
        options={"temperature": 0.1, "num_predict": 200},
    )
    raw = response["message"]["content"].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"verdict": "discard", "description": f"[unparseable] {raw[:200]}"}


def main(video_path: str, timestamp: float) -> None:
    video = Path(video_path)
    print(f"Video:     {video}")
    print(f"Timestamp: {timestamp}s")

    frame = extract_frame(video, timestamp)
    print(f"Frame:     {frame} ({frame.stat().st_size / 1024:.0f} KB)")

    print(f"\nVLM ({VLM_MODEL}) analyzing...")
    result = classify(frame)

    print(f"\n{'=' * 60}")
    print(f"VERDICT:     {result['verdict']}")
    print(f"DESCRIPTION: {result['description']}")
    print(f"{'=' * 60}")

    frame.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python tests/smoke_vlm.py <video_file> <timestamp_seconds>")
        sys.exit(1)
    main(sys.argv[1], float(sys.argv[2]))