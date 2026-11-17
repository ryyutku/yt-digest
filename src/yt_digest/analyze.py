# src/yt_digest/analyze.py

"""Build prompt, call LLM provider, validate response into Analysis."""
from __future__ import annotations

import re
from typing import Any

from yt_digest.models import Analysis, KeyMoment, Transcript
from yt_digest.providers import get_llm_provider
from yt_digest.providers.base import LLMProvider

_MAX_TRANSCRIPT_CHARS = 100_000

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
        "key_moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp": {"type": "number"},
                    "title": {"type": "string"},
                    "reason": {"type": "string"},
                    "cue_strength": {
                        "type": "string",
                        "enum": ["strong", "weak", "implied"],
                    },
                },
                "required": ["timestamp", "title", "reason", "cue_strength"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "themes", "key_moments"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You are an expert technical summarizer analyzing a YouTube video transcript. "
    "You return structured JSON only."
)


def _build_user_prompt(transcript: Transcript) -> str:
    body = transcript.as_text(with_timestamps=True)
    if len(body) > _MAX_TRANSCRIPT_CHARS:
        half = _MAX_TRANSCRIPT_CHARS // 2
        body = (
            body[:half]
            + "\n\n[...middle of transcript truncated...]\n\n"
            + body[-half:]
        )

    duration_min = transcript.duration / 60

    return f"""Analyze this transcript from a {duration_min:.0f}-minute video.

Each transcript line is prefixed with [HH:MM:SS].

## SUMMARY REQUIREMENTS

Write a detailed markdown summary a student could study from without watching
the video. Include:

1. **Overview** — 2-3 sentences on what the video teaches and who it's for
2. **Detailed walkthrough** — go through the content section by section.
   For each major concept or step:
   - Name the concept
   - Explain what it is (one or two sentences)
   - Say what the speaker says about it, especially *why* they emphasize it
   - Include specific examples the speaker uses — variable names, numbers,
     function names, dataset names, code snippets mentioned
3. **Key takeaways** — 3-5 bullet points a viewer should remember

Rules:
- Preserve technical terms exactly as spoken
- Quote specific examples verbatim when meaningful
- Do NOT be brief. Aim for 300-800 words depending on video length.
- Do NOT invent content not in the transcript.
- Use markdown: ## for sections, **bold** for emphasis, bullets for lists.

## INLINE IMAGE MARKERS — MANDATORY

You MUST insert exactly one marker per visual concept in the walkthrough.
Target: one marker every 2-3 walkthrough sections, minimum 6 markers total
for a video of this length.

Format — a marker must be on its own line, immediately after the sentence
that describes the visual:

    [[IMAGE: <exact timestamp as a decimal number>]]

The <timestamp> MUST be one of the timestamps you list in key_moments.

Concrete example — if your key_moments includes
{{timestamp: 22.0, title: "import numpy"}},
write:

    ## 1. Importing libraries
    The instructor imports numpy, pandas, matplotlib, and yfinance.

    [[IMAGE: 22.0]]

    A code editor showing the import statements.

Then continue with the next section.

DO NOT put markers in Overview or Key Takeaways. DO NOT write the marker
inside a code block or inline. It must be on its own paragraph line.

## THEMES

3-6 short topic labels.

## KEY MOMENTS

Return EVERY moment where the speaker's language suggests something appeared
or will appear on screen. No upper limit — 5 for a talking-head interview,
40 for a dense code tutorial are both correct. Let the transcript decide.

For each moment:
- timestamp: seconds, within 0 to {transcript.duration:.0f}
- title: 3-8 word label like "binary search tree diagram"
- reason: what you think is on screen and why
- cue_strength: one of "strong", "weak", "implied"
    strong  — explicit verbal cue: "here's", "as you can see", "let me show",
              "look at this", "on the screen", "notice", "watch"
    weak    — implied visual: "we draw a box", "the chart shows", "this code does"
    implied — no verbal cue, but content likely needs visual support

Only include VISUAL moments: diagrams, code, slides, charts, demos, whiteboards.
Exclude talking-head shots, transitions, and generic reactions.

TRANSCRIPT:
{body}"""


def analyze(
    transcript: Transcript,
    llm_provider: LLMProvider | None = None,
) -> Analysis:
    """Run LLM analysis. If no provider is passed, use the configured default."""
    if llm_provider is None:
        llm_provider = get_llm_provider()

    print(f"[analyze] using provider '{llm_provider.name}'")
    raw = llm_provider.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=_build_user_prompt(transcript),
        schema=ANALYSIS_SCHEMA,
        max_tokens=8192,
    )
    return _validate(raw, transcript)


def _validate(data: dict[str, Any], transcript: Transcript) -> Analysis:
    summary = str(data.get("summary", "")).strip()
    if not summary:
        raise ValueError("LLM returned no summary")

    themes = [
        str(t)[:60] for t in (data.get("themes") or []) if isinstance(t, str)
    ][:6]

    key_moments: list[KeyMoment] = []
    seen: list[float] = []
    for m in data.get("key_moments") or []:
        if not isinstance(m, dict):
            continue
        try:
            ts = float(m.get("timestamp", -1))
        except (TypeError, ValueError):
            continue
        if ts < 0 or ts > transcript.duration:
            continue
        if any(abs(ts - prev) < 2.0 for prev in seen):
            continue
        key_moments.append(
            KeyMoment(
                timestamp=ts,
                title=str(m.get("title", "Untitled"))[:120],
                reason=str(m.get("reason", ""))[:300],
                cue_strength=m.get("cue_strength", "weak"),
            )
        )
        seen.append(ts)

    key_moments.sort(key=lambda m: m.timestamp)

    marker_count = len(re.findall(r"\[\[IMAGE:", summary))
    print(f"[analyze] {len(key_moments)} key moments, "
          f"{marker_count} image markers in summary")

    return Analysis(summary=summary, themes=themes, key_moments=key_moments)