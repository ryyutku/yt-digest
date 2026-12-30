# src/yt_digest/pipeline.py

"""Orchestrate the full pipeline. UI-agnostic — CLI, GUI and MCP all call `run()`.

Work that doesn't depend on each other overlaps: the speech model loads while
the audio downloads, and the video is fetched and scanned for scene changes
while the transcript is made and summarized.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from pathlib import Path
from typing import Callable

from yt_digest import config
from yt_digest.models import DigestResult, Transcript, VideoRef
from yt_digest.providers.base import LLMProvider, VLMProvider

ProgressCallback = Callable[[str, float], None]


class DigestCancelled(Exception):
    """Raised by run() after `cancel_event` is set."""


def _preload(engine) -> threading.Thread | None:
    """Start loading a model in the background, if the engine supports it."""
    if not hasattr(engine, "preload"):
        return None

    def load() -> None:
        try:
            engine.preload()
        except Exception:  # noqa: BLE001 - reported when the engine is really used
            pass

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    return thread


def _get_transcript(
    url: str,
    transcriber,
    captions: bool,
    refresh: bool,
    check: Callable[[], None],
    state: dict,
) -> tuple[VideoRef, Transcript]:
    from yt_digest.download import _fetch_title, download_audio, extract_video_id
    from yt_digest.history import cache_file, read_json, write_json
    from yt_digest.transcribe import fetch_captions, get_transcriber

    video_id = extract_video_id(url)

    def ref() -> VideoRef:
        return VideoRef(video_id=video_id, url=url, title=_fetch_title(url))

    def load(source: str) -> Transcript | None:
        data = None if refresh else read_json(cache_file("transcripts", f"{video_id}.{source}"))
        if data:
            print(f"[transcribe] using cached transcript ({source})")
            return Transcript(**data)
        return None

    whisper_key = config.WHISPER_MODEL.replace("/", "_").replace("\\", "_").replace(":", "_")
    if transcriber is None:
        # In quick mode an existing Whisper transcript is as good as captions.
        cached = load(whisper_key) or (load("captions") if captions else None)
        if cached:
            return ref(), cached
        if captions:
            state["stage"] = "Fetching captions"
            transcript = fetch_captions(url)
            if transcript:
                write_json(
                    cache_file("transcripts", f"{video_id}.captions"), transcript.model_dump()
                )
                return ref(), transcript
            print("[transcribe] no captions; using Whisper")

    engine = transcriber or get_transcriber()
    loader = _preload(engine)

    def on_download(frac: float) -> None:
        check()
        state["part"] = 0.3 * frac

    state["stage"] = "Downloading audio"
    video_ref, audio_path = download_audio(url, hook=on_download)

    if loader:
        state["stage"] = "Loading speech model"
        loader.join()

    def on_transcribe(frac: float) -> None:
        check()
        state["part"] = 0.3 + 0.7 * frac

    state["stage"] = "Transcribing audio"
    transcript = engine.transcribe(audio_path, on_transcribe)
    if transcriber is None:
        write_json(cache_file("transcripts", f"{video_id}.{whisper_key}"), transcript.model_dump())
    return video_ref, transcript


def run(
    url: str,
    progress_callback: ProgressCallback | None = None,
    skip_screenshots: bool = False,
    llm_provider: LLMProvider | None = None,
    vlm_provider: VLMProvider | None = None,
    transcriber=None,
    *,
    quick: bool = False,
    captions: bool | None = None,
    refresh: bool = False,
    cancel_event: threading.Event | None = None,
    on_summary: Callable[[DigestResult], None] | None = None,
) -> tuple[DigestResult, Path]:
    """Run the full pipeline.

    Args:
        url: YouTube URL
        progress_callback: called as (stage_name, fraction_0_to_1)
        skip_screenshots: if True, skip capture/verify entirely
        llm_provider: override the configured LLM provider
        vlm_provider: override the configured VLM provider
        transcriber: override the configured transcription backend
        quick: short summary only — captions when available, no screenshots or PDF
        captions: prefer YouTube captions to Whisper (default: PREFER_CAPTIONS)
        refresh: ignore the cached transcript and summary
        cancel_event: set it from another thread to stop; run() raises DigestCancelled
        on_summary: called with the summary as soon as it is ready, before screenshots

    Callbacks run on the calling thread.

    Returns:
        (DigestResult, Path to .docx)
    """
    from yt_digest.align import align
    from yt_digest.analyze import analyze
    from yt_digest.capture import capture_all
    from yt_digest.document import write_document
    from yt_digest.download import download_video_hires, extract_video_id
    from yt_digest.history import save_digest
    from yt_digest.providers import get_llm_provider, get_vlm_provider
    from yt_digest.signals import detect_scenes
    from yt_digest.verify import verify_all

    extract_video_id(url)  # reject a bad URL before starting any work
    started = time.perf_counter()
    stop = threading.Event()  # also set on failure, so background work ends too

    def check() -> None:
        if stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
            raise DigestCancelled("Cancelled")

    def report(stage: str, frac: float) -> None:
        check()
        if progress_callback:
            progress_callback(stage, frac)

    def wait(future: Future, state: dict, start: float, end: float):
        """Wait for background work, passing on its progress from this thread."""
        last = None
        while not future.done():
            now = (state["stage"], start + (end - start) * min(state.get("part", 0.0), 1.0))
            if now != last:
                report(*now)
                last = now
            check()
            wait_for([future], timeout=0.2)
        return future.result()

    if captions is None:
        captions = config.PREFER_CAPTIONS
    screenshots_wanted = not (skip_screenshots or quick)

    # Built up front so a missing key or model name fails now, not minutes in.
    if llm_provider is None:
        llm_provider = get_llm_provider()
    if screenshots_wanted and vlm_provider is None:
        vlm_provider = get_vlm_provider()

    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="yt-digest")
    try:
        audio_state = {"stage": "Starting"}
        transcript_job = pool.submit(
            _get_transcript, url, transcriber, captions or quick, refresh, check, audio_state
        )

        video_state = {"stage": "Downloading video"}

        def scan_video():
            # A local text model needs the GPU first, so don't compete with it.
            if llm_provider.name != "ollama":
                _preload(vlm_provider)
            _, path = download_video_hires(url, hook=lambda _frac: check())
            video_state["stage"] = "Detecting scene changes"
            return path, detect_scenes(path, check=check)

        video_job = pool.submit(scan_video) if screenshots_wanted else None

        ref, transcript = wait(transcript_job, audio_state, 0.0, 0.45)
        if not transcript.segments:
            raise RuntimeError("No speech was found in this video, so there is nothing to summarize.")

        llm_state = {"stage": "Analyzing with LLM"}
        analysis = wait(
            pool.submit(analyze, transcript, llm_provider, quick=quick, refresh=refresh),
            llm_state, 0.45, 0.45,
        )
        result = DigestResult(ref=ref, transcript=transcript, analysis=analysis)
        print(f"[pipeline] summary ready after {time.perf_counter() - started:.1f}s")
        if on_summary:
            on_summary(result)

        if video_job is not None:
            try:
                video_path, scenes = wait(video_job, video_state, 0.60, 0.70)
                aligned = align(analysis.key_moments, scenes)
                shot_state = {"stage": "Capturing frames"}
                bursts = wait(
                    pool.submit(
                        capture_all, url, ref.video_id, aligned.all_candidates,
                        transcript.duration, video_path, check,
                    ),
                    shot_state, 0.70, 0.72,
                )
                shot_state = {"stage": "Verifying frames with VLM"}

                def on_verify(frac: float) -> None:
                    check()
                    shot_state["part"] = frac

                result.screenshots = wait(
                    pool.submit(
                        verify_all, bursts, ref.video_id, vlm_provider,
                        result.warnings, on_verify,
                    ),
                    shot_state, 0.72, 0.94,
                )
            except DigestCancelled:
                raise
            except Exception as e:  # noqa: BLE001 - the summary is still worth having
                print(f"[pipeline] screenshots failed: {type(e).__name__}: {e}")
                result.warnings.append(f"Screenshots were skipped: {e}")

        report("Writing document", 0.95)
        output_path = write_document(result, pdf=False if quick else None)
        save_digest(result, output_path, quick)
        print(f"[pipeline] finished in {time.perf_counter() - started:.1f}s")
        if progress_callback:
            progress_callback("Done", 1.0)
        return result, output_path
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
