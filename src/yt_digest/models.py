# src/yt_digest/models.py

"""Data contracts for the entire pipeline.

Everything that crosses a module boundary is one of these types.
If a function returns a plain dict, something has gone wrong.
"""
from __future__ import annotations

import re
from datetime import timedelta

from typing import Literal

from pydantic import BaseModel, Field


_INLINE_RE = re.compile(
    r"\*\*(.+?)\*\*|(?<![\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])|`([^`]+)`"
)


def inline_pieces(text: str) -> list[tuple[str, str]]:
    """Split a line of Markdown into (text, "" | "bold" | "italic" | "code")."""
    pieces, end = [], 0
    for m in _INLINE_RE.finditer(text):
        pieces.append((text[end:m.start()], ""))
        style = ("bold", "italic", "code")[m.lastindex - 1]
        inner = m[m.lastindex]
        pieces.append((inner.replace("`", "") if style == "bold" else inner, style))
        end = m.end()
    pieces.append((text[end:], ""))
    return [p for p in pieces if p[0]]


def format_ts(seconds: float) -> str:
    """Convert seconds to HH:MM:SS."""
    return str(timedelta(seconds=int(seconds)))


class VideoRef(BaseModel):
    """Identifies the source video."""
    video_id: str
    url: str
    title: str | None = None


class TranscriptSegment(BaseModel):
    """One chunk of speech, with precise start/end times."""
    start: float
    end: float
    text: str


class Transcript(BaseModel):
    """The full transcribed audio, with timestamps."""
    segments: list[TranscriptSegment]
    language: str
    duration: float  # total audio duration in seconds

    def as_text(self, with_timestamps: bool = False) -> str:
        """Flatten to a single string. Used by the analyzer."""
        if not with_timestamps:
            return " ".join(s.text.strip() for s in self.segments)
        return "\n".join(
            f"[{format_ts(s.start)}] {s.text.strip()}" for s in self.segments
        )

    def as_prompt(self, line_seconds: float = 0.0) -> str:
        """Text for the LLM, each line prefixed with its start in seconds.

        `line_seconds` joins short segments into longer lines to save tokens.
        """
        lines: list[str] = []
        line_start = float("-inf")
        for s in self.segments:
            if s.start - line_start < line_seconds:
                lines[-1] += " " + s.text.strip()
            else:
                line_start = s.start
                lines.append(f"[{s.start:.0f}] {s.text.strip()}")
        return "\n".join(lines)

    def around(self, timestamp: float, window: float = 5.0) -> str:
        """Get transcript text within `window` seconds of a timestamp."""
        lo, hi = timestamp - window, timestamp + window
        return " ".join(
            s.text.strip() for s in self.segments if lo <= s.start <= hi
        )


class KeyMoment(BaseModel):
    """A timestamp the LLM flagged as visually important."""
    timestamp: float
    title: str
    reason: str
    cue_strength: Literal["strong", "weak", "implied"] = "weak"


class Analysis(BaseModel):
    """Output of the analyzer stage."""
    summary: str
    key_moments: list[KeyMoment] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)

class DigestResult(BaseModel):
    """The final assembled artifact."""
    ref: VideoRef
    transcript: Transcript
    analysis: Analysis
    screenshots: list[Screenshot] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)  # non-fatal problems

class Screenshot(BaseModel):
    timestamp: float
    path: str
    caption: str | None = None
    verified: bool = False
    original_llm_ts: float | None = None  # LLM's guess before snapping

# Resolve forward references now that all classes in this module are defined.
# Needed because of `from __future__ import annotations` — Pydantic resolves
# lazily otherwise, which has caused stale class identity issues in this file.
for _model in (VideoRef, TranscriptSegment, Transcript, KeyMoment, Analysis, Screenshot, DigestResult):
    _model.model_rebuild()