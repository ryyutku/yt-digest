"""Offline tests: fake models and a generated video, no network or API quota."""
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from yt_digest import analyze, capture, config, pipeline, signals, transcribe, verify
from yt_digest.align import AlignedCandidate
from yt_digest.download import extract_video_id
from yt_digest.history import list_digests
from yt_digest.models import Transcript, TranscriptSegment, VideoRef

URL = "https://www.youtube.com/watch?v=abcdefghijk"
SRC = str(Path(__file__).parent.parent / "src")


def make_transcript(count=30, step=2.0):
    return Transcript(
        segments=[
            TranscriptSegment(start=i * step, end=(i + 1) * step, text=f"sentence number {i}")
            for i in range(count)
        ],
        language="en",
        duration=count * step,
    )


class FakeLLM:
    name = "fake"
    model = "fake-1"

    def __init__(self):
        self.prompts = []

    def generate_json(self, system_prompt, user_prompt, schema, max_tokens=8192):
        self.prompts.append(user_prompt)
        answer = {
            "summary": "## Overview\n\nHello **world**\n\n[[IMAGE: 20]]",
            "walkthrough_sections": "## Part\n\nText",
            "overview": "All of it",
            "key_takeaways": ["One"],
            "themes": ["testing"],
            "key_moments": [
                {"timestamp": 20, "title": "A slide", "reason": "shown", "cue_strength": "strong"}
            ],
        }
        return {k: answer[k] for k in schema["properties"]}


class FakeVLM:
    name = "fakevlm"
    model = "v1"

    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def classify_burst(self, images, prompt, schema, max_tokens=300):
        self.calls += 1
        assert len(images) == 1 and images[0][:2] == b"\xff\xd8"
        if self.fail:
            raise RuntimeError("model exploded")
        return {"verdict": "keep", "description": "a slide"}


class FakeTranscriber:
    name = "fake"

    def transcribe(self, audio_path, progress_callback=None):
        return make_transcript()


@pytest.fixture
def video(isolated):
    """60 seconds; the picture changes completely every 10 seconds."""
    import av
    import numpy as np

    path = isolated / "video.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        stream.codec_context.gop_size = 10
        for i in range(300):
            blocks = np.random.default_rng(i // 50).integers(0, 255, (9, 16, 3), dtype=np.uint8)
            picture = blocks.repeat(20, axis=0).repeat(20, axis=1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture
def offline(video, monkeypatch):
    ref = VideoRef(video_id="abcdefghijk", url=URL, title="Test video")
    monkeypatch.setattr("yt_digest.download.download_audio", lambda url, hook=None: (ref, video))
    monkeypatch.setattr("yt_digest.download.download_video_hires", lambda url, hook=None: (ref, video))
    monkeypatch.setattr("yt_digest.download._fetch_title", lambda url: "Test video")


@pytest.mark.parametrize("url", [
    URL,
    "https://youtu.be/abcdefghijk?t=5",
    "https://m.youtube.com/watch?app=desktop&v=abcdefghijk",
    "https://www.youtube.com/live/abcdefghijk",
    "https://www.youtube.com/shorts/abcdefghijk",
])
def test_video_id(url):
    assert extract_video_id(url) == "abcdefghijk"


def test_bad_url():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/watch?v=abcdefghijk")


def test_scenes_and_frames(video):
    scenes = signals.detect_scenes(video)
    assert [round(t) for t in scenes.timestamps] == [10, 20, 30, 40, 50]
    candidates = [AlignedCandidate(source="scene", timestamp=t) for t in scenes.timestamps]
    bursts = capture.capture_all(URL, "abcdefghijk", candidates, 60.0, video)
    # 50s is within 10s of the end, so it is skipped.
    assert [round(b.candidate.timestamp) for b in bursts] == [10, 20, 30, 40]


def test_repeated_pictures_are_dropped(video):
    same_scene = [AlignedCandidate(source="scene", timestamp=t) for t in (11.0, 13.0)]
    assert len(capture.capture_all(URL, "abcdefghijk", same_scene, 60.0, video)) == 1


def test_full_run(offline):
    stages, early = [], []
    llm, vlm = FakeLLM(), FakeVLM()
    result, path = pipeline.run(
        URL, progress_callback=lambda s, f: stages.append((s, f)),
        llm_provider=llm, vlm_provider=vlm, transcriber=FakeTranscriber(),
        on_summary=lambda r: early.append(len(r.screenshots)),
    )
    assert path.exists() and result.screenshots and not result.warnings
    assert early == [0]  # the summary arrives before any screenshot
    fractions = [f for _, f in stages]
    assert fractions == sorted(fractions) and stages[-1] == ("Done", 1.0)
    assert [d["docx"] for d in list_digests()] == [str(path.resolve())]

    # The same video again costs nothing.
    calls = vlm.calls
    pipeline.run(URL, llm_provider=llm, vlm_provider=vlm, transcriber=FakeTranscriber())
    assert len(llm.prompts) == 1 and vlm.calls == calls


def test_original_positional_arguments_still_work(offline):
    result, _ = pipeline.run(URL, None, True, FakeLLM(), None, FakeTranscriber())
    assert result.screenshots == []


def test_vision_failures_are_reported_and_not_cached(offline):
    args = {"llm_provider": FakeLLM(), "transcriber": FakeTranscriber()}
    result, _ = pipeline.run(URL, vlm_provider=FakeVLM(fail=True), **args)
    assert not result.screenshots and "model exploded" in result.warnings[0]
    result, _ = pipeline.run(URL, vlm_provider=FakeVLM(), **args)
    assert result.screenshots  # retried, not remembered as "discard"


def test_cancel(offline):
    event = threading.Event()
    event.set()
    with pytest.raises(pipeline.DigestCancelled):
        pipeline.run(URL, llm_provider=FakeLLM(), transcriber=FakeTranscriber(),
                     skip_screenshots=True, cancel_event=event)


def test_long_transcript_chunks_use_video_time(monkeypatch):
    monkeypatch.setattr(config, "ANALYZE_MAX_SINGLE_CHARS", 1500)
    monkeypatch.setattr(config, "ANALYZE_CHUNK_TARGET_CHARS", 1000)
    llm = FakeLLM()
    result = analyze.analyze(make_transcript(150), llm)
    assert len(llm.prompts) > 3 and "## Detailed Walkthrough" in result.summary
    # Later chunks must be described by their real position, not from zero.
    last_chunk = llm.prompts[-2]
    assert "timestamp: seconds, between 0 and" not in last_chunk
    assert "and 300" in last_chunk


def test_quick_long_transcript_is_merged(monkeypatch):
    monkeypatch.setattr(config, "ANALYZE_MAX_SINGLE_CHARS", 1500)
    llm = FakeLLM()
    result = analyze.analyze(make_transcript(300), llm, quick=True)
    assert len(llm.prompts) > 2 and result.key_moments


def test_captions_are_joined_without_overlap():
    segments = transcribe._parse_json3({"events": [
        {"tStartMs": 0, "dDurationMs": 5000, "segs": [{"utf8": "hello"}, {"utf8": " there"}]},
        {"tStartMs": 2000, "dDurationMs": 100, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 3000, "dDurationMs": 4000, "segs": [{"utf8": "friend."}]},
        {"tStartMs": 7000, "dDurationMs": 1000, "segs": [{"utf8": "next"}]},
    ]})
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0, 7, "hello there friend."), (7, 8, "next"),
    ]


def test_inline_markdown():
    from yt_digest.equations import inline_pieces

    assert inline_pieces("a **b `c`** *d* `e*f*` 2 * 3 * 4") == [
        ("a ", ""), ("b c", "bold"), (" ", ""), ("d", "italic"), (" ", ""),
        ("e*f*", "code"), (" 2 * 3 * 4", ""),
    ]


def test_long_whisper_blocks_are_split():
    text = " ".join(f"This is sentence number {i}." for i in range(12))
    parts = transcribe._split_long(100.0, 130.0, text)
    assert len(parts) >= 3 and parts[0].start == 100.0 and parts[-1].end == 130.0
    assert " ".join(p.text for p in parts) == text
    assert all(a.end == b.start for a, b in zip(parts, parts[1:]))
    assert len(transcribe._split_long(0.0, 5.0, "")) == 1


@pytest.mark.parametrize("provider", ["groq", "anthropic", "gemini", "openai-compat", "ollama"])
@pytest.mark.parametrize("kind", ["llm", "vlm"])
def test_every_provider_can_be_built(provider, kind):
    from yt_digest.providers import make_provider

    engine = make_provider(kind, provider, "some-model", "key", "http://localhost:9")
    assert callable(getattr(engine, "generate_json" if kind == "llm" else "classify_burst"))


def test_fatal_errors_stop_at_once():
    error = RuntimeError("nope")
    error.status_code = 401
    assert verify._is_fatal_error(error)
    assert not verify._is_fatal_error(RuntimeError("request has 1401 tokens"))


def test_env_file_in_working_folder_is_used(tmp_path):
    (tmp_path / ".env").write_text("LLM_MODEL=from-my-folder\n", encoding="utf-8")
    code = f"import sys; sys.path.insert(0, {SRC!r}); from yt_digest import config; print(config.LLM_MODEL)"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLM_", "VLM_"))}
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert out.stdout.strip() == "from-my-folder", out.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == [".env"]  # importing creates nothing


@pytest.mark.parametrize("latex, text", [
    (r"dS_t = \mu S_t dt", "dSₜ = μSₜdt"),
    (r"\sum_{i=1}^{n} x_i^2", "∑ᵢ₌₁ⁿxᵢ²"),
    (r"\frac{1}{2}\sigma^2", "(1/2)σ²"),
    (r"\begin{aligned}a&=b\\ c&=d\end{aligned}", "a, = b; c, = d"),
])
def test_equations(latex, text):
    from yt_digest.equations import to_omml, to_text

    assert to_omml(latex) is not None
    assert to_text(latex) == text


def test_equations_are_told_apart_from_prices_and_code():
    from yt_digest.equations import inline_pieces, tidy, to_omml

    def styles(s):
        return [style for _, style in inline_pieces(s) if style]

    assert styles("costs $5 and $10, or $5-$10 a year") == []
    assert styles("`$HOME_X`") == ["code"]
    assert styles(r"\(x^2\), $a_1$ and **bold \(y\)**") == ["math", "math", "bold", "math"]
    assert tidy("\\[\n a = b \n\\]") == r"\[ a = b \]"
    assert tidy("\x0crac{a}{b} \x01") == r"\frac{a}{b} "  # badly escaped JSON
    assert to_omml(r"\frac{") is None


def test_document_has_real_equations(tmp_path):
    from docx import Document

    from yt_digest.document import _render_markdown

    doc = Document()
    _render_markdown(doc, "\\[ E = mc^2 \\]\n```python\nx = 1\n```\nbad \\(\\frac{\\)", [])
    doc.save(tmp_path / "t.docx")
    first, code, bad = Document(tmp_path / "t.docx").paragraphs
    assert "<m:oMath>" in first._p.xml and "\\[" not in first.text
    assert code.text == "x = 1"
    assert bad.text.startswith("bad")


def test_folders_are_relative_to_the_env_file(tmp_path):
    (tmp_path / ".env").write_text("CACHE_DIR=./cache\nOUTPUT_DIR=out\n")
    inner = tmp_path / "inner"
    inner.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("CACHE_DIR", "OUTPUT_DIR")}
    env["PYTHONPATH"] = str(Path(__file__).parent.parent / "src")
    out = subprocess.run(
        [sys.executable, "-c", "from yt_digest import config as c; print(c.CACHE_DIR); print(c.OUTPUT_DIR)"],
        cwd=inner, env=env, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert [Path(p) for p in out] == [tmp_path.resolve() / "cache", tmp_path.resolve() / "out"]


def test_openai_gets_the_settings_it_accepts():
    from yt_digest.providers.openai_compat_provider import _limits

    assert set(_limits("https://api.openai.com/v1", 100, 0.3)) == {"max_completion_tokens"}
    assert set(_limits("http://localhost:1234/v1", 100, 0.3)) == {"max_tokens", "temperature"}


def test_saved_keys_are_not_plain_text(tmp_path, monkeypatch):
    gui = pytest.importorskip("yt_digest.gui")
    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "s.json")
    assert gui.save_settings({"keys": {"groq": "secret-key", "gemini": ""}})
    if sys.platform == "win32":
        assert "secret-key" not in (tmp_path / "s.json").read_text()
    assert gui.load_settings()["keys"] == {"groq": "secret-key", "gemini": ""}
