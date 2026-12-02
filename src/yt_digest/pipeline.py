# src/yt_digest/pipeline.py

"""Orchestrate the full pipeline. UI-agnostic — CLI, Flask, Streamlit all call `run()`."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from yt_digest.align import align
from yt_digest.analyze import analyze
from yt_digest.capture import capture_all
from yt_digest.document import write_document
from yt_digest.download import download_audio, download_video_lowres
from yt_digest.models import DigestResult
from yt_digest.providers.base import LLMProvider, VLMProvider
from yt_digest.signals import detect_scenes
from yt_digest.transcribe import Transcriber, transcribe
from yt_digest.verify import verify_all

ProgressCallback = Callable[[str, float], None]


def run(
    url: str,
    progress_callback: ProgressCallback | None = None,
    skip_screenshots: bool = False,
    llm_provider: LLMProvider | None = None,
    vlm_provider: VLMProvider | None = None,
    transcriber: Transcriber | None = None,
) -> tuple[DigestResult, Path]:
    """Run the full pipeline.

    Args:
        url: YouTube URL
        progress_callback: called as (stage_name, fraction_0_to_1)
        skip_screenshots: if True, skip capture/verify entirely
        llm_provider: override the configured LLM provider
        vlm_provider: override the configured VLM provider
        transcriber: override the configured transcription backend

    Returns:
        (DigestResult, Path to .docx)
    """

    def report(stage: str, frac: float) -> None:
        if progress_callback:
            progress_callback(stage, frac)

    report("Downloading audio", 0.0)
    ref, audio_path = download_audio(url)

    # --- Fire off video download in the background (if we need it) ---
    # Transcription + LLM analysis don't depend on the video file, so we can
    # overlap the download with them. Saves 15-60s depending on video length.
    video_holder: dict = {}
    video_thread: threading.Thread | None = None

    if not skip_screenshots:
        def _bg_download_video() -> None:
            try:
                _, vp = download_video_lowres(url)
                video_holder["path"] = vp
            except Exception as e:  # noqa: BLE001
                video_holder["error"] = e

        video_thread = threading.Thread(target=_bg_download_video, daemon=True)
        video_thread.start()

    report("Transcribing audio", 0.10)
    transcript = transcribe(audio_path, transcriber=transcriber)

    report("Analyzing with LLM", 0.40)
    analysis = analyze(transcript, llm_provider=llm_provider)

    screenshots = []
    if not skip_screenshots:
        report("Waiting for video download", 0.55)
        if video_thread is not None:
            video_thread.join()
        if "error" in video_holder:
            raise video_holder["error"]
        video_path = video_holder["path"]

        report("Detecting scene changes", 0.62)
        scene_stats = detect_scenes(video_path)

        report("Aligning candidates", 0.65)
        aligned = align(
            analysis.key_moments,
            scene_stats,
            snap_tolerance=10.0,
            uniform_interval=60.0,
            uniform_min_gap=45.0,
        )
        candidates = aligned.all_candidates
        print(f"[pipeline] {len(candidates)} candidates after alignment")

        report("Downloading 720p segments", 0.70)
        bursts = capture_all(url, ref.video_id, candidates, transcript.duration)

        report("Verifying frames with VLM", 0.88)
        screenshots = verify_all(bursts, ref.video_id, vlm_provider=vlm_provider)
        print(f"[pipeline] {len(screenshots)} screenshots verified")

    result = DigestResult(
        ref=ref,
        transcript=transcript,
        analysis=analysis,
        screenshots=screenshots,
    )

    report("Writing document", 0.97)
    output_path = write_document(result)
    report("Done", 1.0)
    return result, output_path