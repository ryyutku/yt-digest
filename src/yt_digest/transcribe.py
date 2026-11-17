# src/yt_digest/transcribe.py

"""Transcription providers. Pluggable backends behind one interface.

Default: faster-whisper large-v3-turbo. When a better model arrives, add a new
Transcriber class and register it in the factory — nothing else changes.

Configure via .env:
    TRANSCRIBE_PROVIDER=faster-whisper
    WHISPER_MODEL=large-v3-turbo
    WHISPER_DEVICE=cuda
    WHISPER_COMPUTE_TYPE=float16
"""
from __future__ import annotations

import os
import site
import sys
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


# --- faster-whisper implementation ---------------------------------------------


def _register_nvidia_dlls() -> None:
    """Windows CUDA DLL registration — must run before faster_whisper import."""
    if sys.platform != "win32":
        return
    try:
        for p in site.getsitepackages():
            nvidia_root = Path(p) / "nvidia"
            if nvidia_root.is_dir():
                for pkg_dir in nvidia_root.iterdir():
                    bin_dir = pkg_dir / "bin"
                    if bin_dir.is_dir():
                        os.environ["PATH"] = (
                            str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                        )
                        try:
                            os.add_dll_directory(str(bin_dir))
                        except (AttributeError, OSError):
                            pass
    except Exception:
        pass


class FasterWhisperTranscriber:
    """faster-whisper (CTranslate2 backend). Default in 2026."""

    name = "faster-whisper"

    def __init__(
        self,
        model: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
    ):
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self._batched = None

    def _load(self):
        if self._batched is None:
            _register_nvidia_dlls()
            from faster_whisper import BatchedInferencePipeline, WhisperModel

            model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._batched = BatchedInferencePipeline(model=model)
        return self._batched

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
            batch_size=16,
        )

        segments: list[TranscriptSegment] = []
        last_reported = -1.0
        for seg in segments_gen:
            segments.append(
                TranscriptSegment(start=seg.start, end=seg.end, text=seg.text.strip())
            )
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


# --- factory -------------------------------------------------------------------


def get_transcriber() -> Transcriber:
    provider = config.TRANSCRIBE_PROVIDER.lower()

    if provider in ("faster-whisper", "faster_whisper", "whisper"):
        return FasterWhisperTranscriber(
            model=config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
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