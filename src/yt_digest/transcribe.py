# src/yt_digest/transcribe.py

"""Transcription providers. Pluggable backends behind one interface.

Default: faster-whisper large-v3-turbo. When a better model arrives, add a new
Transcriber class and register it in the factory — nothing else changes.

Configure via .env:
    TRANSCRIBE_PROVIDER=faster-whisper
    WHISPER_MODEL=large-v3-turbo
    WHISPER_DEVICE=auto
    WHISPER_COMPUTE_TYPE=auto
"""
from __future__ import annotations

import json
import os
import re
import site
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

from yt_digest import config
from yt_digest.models import Transcript, TranscriptSegment


# --- interface -----------------------------------------------------------------


class Transcriber(Protocol):
    """Any class with this method can be plugged in as the transcription backend."""

    name: str

    def transcribe(
        self,
        audio_path: Path,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Transcript:
        ...


_MAX_SEGMENT = 10.0  # seconds; longer blocks are split at sentence ends


# --- faster-whisper implementation ---------------------------------------------


def _register_nvidia_dlls() -> None:
    """Windows CUDA DLL registration — must run before faster_whisper import."""
    if sys.platform != "win32":
        return
    import ctranslate2

    # Either the nvidia-* pip packages, or DLLs placed beside ctranslate2 (as
    # the packaged app does).
    roots = [Path(ctranslate2.__file__).parent]
    if not config.FROZEN:
        for site_dir in site.getsitepackages():
            roots += (Path(site_dir) / "nvidia").glob("*/bin")
    for root in roots:
        os.environ["PATH"] = str(root) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(root))
        except OSError:
            pass


def _gpu_usable() -> bool:
    """True if there is an NVIDIA GPU and its CUDA 12 libraries can be loaded."""
    import ctypes

    import ctranslate2

    if ctranslate2.get_cuda_device_count() < 1:
        return False
    if sys.platform == "win32":
        try:
            ctypes.WinDLL("cublas64_12.dll")
        except OSError:
            print("[transcribe] GPU found but CUDA 12 libraries are missing; using CPU")
            return False
    return True


def _split_long(start: float, end: float, text: str) -> list[TranscriptSegment]:
    """Break a long segment at sentence ends, estimating times from text length.

    Batched Whisper returns blocks of up to 30s. Asking it for finer timestamps
    is several times slower; this is accurate to a few seconds and free.
    """
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?。！？])\s+", text):
        seconds = len(sentence) / max(len(text), 1) * (end - start)
        if pieces and len(pieces[-1]) / len(text) * (end - start) + seconds <= _MAX_SEGMENT:
            pieces[-1] += " " + sentence
        else:
            pieces.append(sentence)

    total = sum(len(p) for p in pieces) or 1
    segments, done = [], 0
    for piece in pieces:
        begin = start + (end - start) * done / total
        done += len(piece)
        segments.append(TranscriptSegment(
            start=round(begin, 2),
            end=round(start + (end - start) * done / total, 2),
            text=piece,
        ))
    return segments


class FasterWhisperTranscriber:
    """faster-whisper (CTranslate2 backend). Default in 2026."""

    name = "faster-whisper"

    def __init__(
        self,
        model: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "auto",
    ):
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self._batched = None

    def _load(self):
        if self._batched is None:
            _register_nvidia_dlls()
            from faster_whisper import BatchedInferencePipeline, WhisperModel

            device, compute_type = self.device, self.compute_type
            if device == "auto":
                device = "cuda" if _gpu_usable() else "cpu"
            if compute_type == "auto":
                compute_type = "float16" if device == "cuda" else "int8"
            print(f"[transcribe] loading {self.model_name} ({device}, {compute_type})")

            def build(local_only: bool):
                return WhisperModel(
                    self.model_name,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=local_only,
                )

            try:
                model = build(True)  # skips the update check on every load
            except Exception:  # noqa: BLE001 - not downloaded yet, or incomplete
                print("[transcribe] fetching the speech model (first run only)...")
                model = build(False)
            self._batched = BatchedInferencePipeline(model=model)
        return self._batched

    def preload(self) -> None:
        """Load the model early so it is ready when the audio arrives."""
        self._load()

    def transcribe(
        self,
        audio_path: Path,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Transcript:
        batched = self._load()
        segments_gen, info = batched.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
            word_timestamps=False,
            batch_size=32,
        )

        segments: list[TranscriptSegment] = []
        last_reported = -1.0
        for seg in segments_gen:
            segments += _split_long(seg.start, seg.end, seg.text.strip())
            if progress_callback and info.duration > 0:
                frac = seg.end / info.duration
                if frac - last_reported >= 0.05:
                    progress_callback(min(frac, 1.0))
                    last_reported = frac

        if progress_callback:
            progress_callback(1.0)

        return Transcript(
            segments=segments,
            language=info.language,
            duration=info.duration,
        )


# --- YouTube captions ----------------------------------------------------------


def _parse_json3(data: dict) -> list[TranscriptSegment]:
    """Join YouTube's few-word caption events into sentence-sized segments."""
    events: list[tuple[float, float, str]] = []
    for event in data.get("events", []):
        text = "".join(s.get("utf8", "") for s in event.get("segs") or [])
        text = " ".join(text.split())
        if text:
            start = event.get("tStartMs", 0) / 1000
            events.append((start, start + event.get("dDurationMs", 0) / 1000, text))

    segments: list[TranscriptSegment] = []
    for i, (start, end, text) in enumerate(events):
        if i + 1 < len(events):
            end = min(end, events[i + 1][0])  # automatic captions overlap
        last = segments[-1] if segments else None
        if last and end - last.start <= 12 and not last.text.endswith((".", "?", "!")):
            last.text += " " + text
            last.end = max(end, last.end)
        else:
            segments.append(TranscriptSegment(start=start, end=max(end, start), text=text))
    return segments


def fetch_captions(url: str) -> Transcript | None:
    """Transcript from YouTube's own captions, or None if there are none."""
    from yt_digest.download import _ydl, fetch_info

    info = fetch_info(url)
    language = info.get("language") or "en"
    manual = info.get("subtitles") or {}
    automatic = info.get("automatic_captions") or {}
    options = [
        manual.get(language),
        next((v for k, v in manual.items() if k.split("-")[0] == language.split("-")[0]), None),
        automatic.get(f"{language}-orig"),
        automatic.get(language),
    ]
    for formats in options:
        track = next((f for f in formats or [] if f.get("ext") == "json3"), None)
        if track is None:
            continue
        try:
            with _ydl() as ydl:
                segments = _parse_json3(json.loads(ydl.urlopen(track["url"]).read()))
        except Exception as e:  # noqa: BLE001 - fall back to Whisper
            print(f"[transcribe] captions unavailable: {str(e)[:120]}")
            return None
        if segments:
            print(f"[transcribe] using YouTube captions ({language})")
            return Transcript(
                segments=segments,
                language=language,
                duration=float(info.get("duration") or segments[-1].end),
            )
    return None


# --- factory -------------------------------------------------------------------


@lru_cache(maxsize=1)
def _shared_whisper(model: str, device: str, compute_type: str) -> FasterWhisperTranscriber:
    # Kept between runs so the GUI and MCP server only load the model once.
    return FasterWhisperTranscriber(model=model, device=device, compute_type=compute_type)


def get_transcriber() -> Transcriber:
    provider = config.TRANSCRIBE_PROVIDER.lower()

    if provider in ("faster-whisper", "faster_whisper", "whisper"):
        return _shared_whisper(
            config.WHISPER_MODEL, config.WHISPER_DEVICE, config.WHISPER_COMPUTE_TYPE
        )

    # Future backends go here:
    # if provider == "parakeet": return ParakeetTranscriber(...)
    # if provider == "openai-whisper-api": return OpenAIWhisperAPITranscriber(...)
    # if provider == "canary": return CanaryTranscriber(...)

    raise ValueError(
        f"Unknown TRANSCRIBE_PROVIDER='{provider}'. "
        f"Supported: faster-whisper. More backends planned."
    )


# --- backward-compatible convenience function -----------------------------------


def transcribe(
    audio_path: Path,
    progress_callback: Callable[[float], None] | None = None,
    transcriber: Transcriber | None = None,
) -> Transcript:
    """Convenience wrapper — uses the configured transcriber if none is passed."""
    if transcriber is None:
        transcriber = get_transcriber()
    return transcriber.transcribe(audio_path, progress_callback)