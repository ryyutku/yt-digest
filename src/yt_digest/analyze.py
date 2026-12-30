# src/yt_digest/analyze.py

"""Analyze a transcript with an LLM: summary + key moments.

Handles both short and long transcripts, and adapts to provider rate limits:
- Short (under config.ANALYZE_MAX_SINGLE_CHARS): single LLM call
- Longer: chunked map-reduce, with auto-split on 413 and auto-retry on 400

The chunk thresholds are configurable because they depend on the provider's
TPM (tokens-per-minute) limit, not its context window. Groq free tier caps at
8,000 TPM; Anthropic and OpenAI are far higher.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from yt_digest import config
from yt_digest.history import cache_file, read_json, write_json
from yt_digest.models import Analysis, KeyMoment, Transcript, TranscriptSegment, format_ts
from yt_digest.providers import get_llm_provider
from yt_digest.providers.base import LLMProvider

MAX_SINGLE_CALL_CHARS = config.ANALYZE_MAX_SINGLE_CHARS
CHUNK_TARGET_CHARS = config.ANALYZE_CHUNK_TARGET_CHARS
CHUNK_OVERLAP_SECONDS = 15

CHUNK_MAX_TOKENS = 4000
COMPOSE_MAX_TOKENS = 2000
QUICK_MAX_TOKENS = 2000
QUICK_LINE_SECONDS = 20  # quick mode joins short transcript lines to save tokens

PROMPT_VERSION = 2  # bump when prompts change, so cached answers are redone

# Hosted providers with large limits. The config defaults apply to the others.
_LARGE_LIMITS = {"anthropic", "gemini", "openai-compat"}

_SYSTEM_PROMPT = (
    "You are an expert technical summarizer analyzing a YouTube video transcript. "
    "You return structured JSON only."
)
_COMPOSE_SYSTEM = (
    "You are an expert editor composing a coherent summary from partial summaries. "
    "You return structured JSON only."
)

# --- Schemas ---

_KEY_MOMENT_ITEM = {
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
}

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
        "key_moments": {"type": "array", "items": _KEY_MOMENT_ITEM},
    },
    "required": ["summary", "themes", "key_moments"],
    "additionalProperties": False,
}

CHUNK_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "walkthrough_sections": {"type": "string"},
        "themes": {"type": "array", "items": {"type": "string"}},
        "key_moments": {"type": "array", "items": _KEY_MOMENT_ITEM},
    },
    "required": ["walkthrough_sections", "themes", "key_moments"],
    "additionalProperties": False,
}

COMPOSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "key_takeaways": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["overview", "key_takeaways"],
    "additionalProperties": False,
}


# --- Public entry point ---


def _limits(provider_name: str) -> tuple[int, int]:
    """(largest single call, target chunk size), in characters."""
    if provider_name in _LARGE_LIMITS and not config.ANALYZE_LIMITS_SET:
        return 80000, 50000
    return config.ANALYZE_MAX_SINGLE_CHARS, config.ANALYZE_CHUNK_TARGET_CHARS


def _workers(provider_name: str) -> int:
    if config.ANALYZE_WORKERS:
        return config.ANALYZE_WORKERS
    return 4 if provider_name in _LARGE_LIMITS else 1


def analyze(
    transcript: Transcript,
    llm_provider: LLMProvider | None = None,
    quick: bool = False,
    refresh: bool = False,
) -> Analysis:
    """Summarize a transcript. `quick` gives a short summary in one small answer.

    Answers are cached by transcript, model and prompt; `refresh` ignores the cache.
    """
    if llm_provider is None:
        llm_provider = get_llm_provider()

    model = getattr(llm_provider, "model", None)
    body = transcript.as_prompt(QUICK_LINE_SECONDS if quick else 0)
    # A custom provider without a model name can't be told apart, so isn't cached.
    path = None
    if model:
        identity = f"{PROMPT_VERSION}|{quick}|{llm_provider.name}|{model}|{body}"
        path = cache_file("analysis", hashlib.sha256(identity.encode()).hexdigest()[:32])
        cached = None if refresh else read_json(path)
        if cached:
            print("[analyze] using cached summary")
            return Analysis(**cached)

    print(
        f"[analyze] using provider '{llm_provider.name}' "
        f"({len(body):,} chars, {transcript.duration / 60:.1f} min)"
    )
    max_single, chunk_target = _limits(llm_provider.name)
    if quick:
        analysis = _analyze_quick(transcript, llm_provider, max_single)
    elif len(body) <= max_single:
        analysis = _analyze_single(transcript, llm_provider)
    else:
        analysis = _analyze_chunked(transcript, llm_provider, chunk_target)

    if path:
        write_json(path, analysis.model_dump())
    return analysis


# --- Quick path ---


def _analyze_quick(
    transcript: Transcript, provider: LLMProvider, max_chars: int
) -> Analysis:
    parts = _split_into_chunks(transcript, max_chars, QUICK_LINE_SECONDS)
    if len(parts) == 1:
        return _validate_full(_ask_quick(parts[0], provider, ""), transcript)

    print(f"[analyze] long video: summarizing {len(parts)} parts")
    notes = _map(
        lambda i: _ask_quick(parts[i], provider, f" This is part {i + 1} of {len(parts)}."),
        len(parts), provider,
    )
    moments = [m for n in notes for m in _parse_moments(n.get("key_moments"), transcript.duration)]
    combined = provider.generate_json(
        system_prompt=_COMPOSE_SYSTEM,
        user_prompt=(
            "These are notes on consecutive parts of one video. Merge them into one "
            f"summary of the whole video.\n{_QUICK_FORMAT}\nFor key_moments return an "
            "empty list.\n\nNOTES:\n"
            + "\n\n".join(str(n.get("summary", "")) for n in notes)
        ),
        schema=ANALYSIS_SCHEMA,
        max_tokens=QUICK_MAX_TOKENS,
    )
    analysis = _validate_full(combined, transcript)
    analysis.key_moments = _dedupe_moments(moments, transcript.duration)
    return analysis


_QUICK_FORMAT = """
summary: markdown, 120-250 words in total:
- one short paragraph with the main point of the video
- then "## Key points" with 4-8 bullets, each one concrete fact, step or argument
Use only what the transcript says. Keep technical terms exactly as spoken.
themes: 3-5 short topic labels."""


def _ask_quick(part: Transcript, provider: LLMProvider, note: str) -> dict[str, Any]:
    return provider.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=(
            f"Summarize this video transcript for someone deciding what to take from it.{note}\n"
            "Each line starts with its time in [seconds].\n"
            f"{_QUICK_FORMAT}\n"
            "key_moments: the 3-6 parts most worth watching. timestamp in seconds, title of "
            "3-8 words, reason in one short sentence, cue_strength \"strong\".\n\n"
            f"TRANSCRIPT:\n{part.as_prompt(QUICK_LINE_SECONDS)}"
        ),
        schema=ANALYSIS_SCHEMA,
        max_tokens=QUICK_MAX_TOKENS,
    )


def _map(fn, count: int, provider: LLMProvider) -> list:
    """Run fn(0..count-1), in parallel where the provider allows it, in order."""
    with ThreadPoolExecutor(max_workers=_workers(provider.name)) as pool:
        return list(pool.map(fn, range(count)))


# --- Single-call path ---


def _analyze_single(transcript: Transcript, provider: LLMProvider) -> Analysis:
    raw = provider.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=_build_single_prompt(transcript),
        schema=ANALYSIS_SCHEMA,
        max_tokens=8192,
    )
    return _validate_full(raw, transcript)


def _build_single_prompt(transcript: Transcript) -> str:
    body = transcript.as_prompt()
    duration_min = transcript.duration / 60
    return f"""Analyze this transcript from a {duration_min:.0f}-minute video.

Each transcript line is prefixed with its start time in [seconds].

## SUMMARY REQUIREMENTS

Write a detailed markdown summary a student could study from:

1. **Overview** — 2-3 sentences on what the video teaches and who it's for
2. **Detailed walkthrough** — go through the content section by section.
   For each major concept or step, name it, explain it, and include specific
   examples the speaker uses (variable names, numbers, function names).
3. **Key takeaways** — 3-5 bullet points a viewer should remember

Rules:
- Preserve technical terms exactly as spoken
- Do NOT be brief. Aim for 300-800 words.
- Do NOT invent content not in the transcript.
- Use markdown: ## headings, **bold**, bullets.

## INLINE IMAGE MARKERS — MANDATORY

Insert one marker per visual concept, minimum 6 total.

Format — the timestamp is in SECONDS, as in the transcript:

    [[IMAGE: 618.0]]

The value MUST exactly match a timestamp from your key_moments list.

## THEMES

3-6 short topic labels.

## KEY MOMENTS

Every moment where the speaker's language suggests something appeared on
screen. No upper limit.

- timestamp: seconds, as in the transcript (e.g. 618.0)
- title: 3-8 word label
- reason: what you think is on screen
- cue_strength: "strong" | "weak" | "implied"

Only VISUAL moments. Exclude talking-head shots and transitions.

TRANSCRIPT:
{body}"""


# --- Chunked path ---


def _analyze_chunked(
    transcript: Transcript, provider: LLMProvider, chunk_target: int
) -> Analysis:
    chunks = _split_into_chunks(transcript, chunk_target)
    if len(chunks) <= 1:
        return _analyze_single(transcript, provider)

    print(
        f"[analyze] transcript too long, splitting into {len(chunks)} chunks "
        f"(target {chunk_target:,} chars each)"
    )

    partials: list[dict[str, Any]] = []
    all_moments: list[KeyMoment] = []
    all_themes: list[str] = []

    def run_chunk(i: int) -> list[dict[str, Any]]:
        chunk = chunks[i]
        print(
            f"[analyze] chunk {i + 1}/{len(chunks)}: "
            f"{format_ts(chunk.segments[0].start)} -> {format_ts(chunk.segments[-1].end)}"
        )
        return _analyze_chunk_recursive(chunk, provider, i + 1, split_depth=0, retry=0)

    for group in _map(run_chunk, len(chunks), provider):
        for partial in group:
            partials.append(partial)
            all_moments.extend(partial["moments"])
            for t in partial["themes"]:
                if t not in all_themes:
                    all_themes.append(t)

    print(f"[analyze] composing final summary from {len(partials)} partials")

    overview = ""
    takeaways_md = ""
    try:
        compose_raw = provider.generate_json(
            system_prompt=_COMPOSE_SYSTEM,
            user_prompt=_build_compose_prompt(partials, transcript.duration),
            schema=COMPOSE_SCHEMA,
            max_tokens=COMPOSE_MAX_TOKENS,
        )
        overview = str(compose_raw.get("overview", "")).strip()

        raw_takeaways = compose_raw.get("key_takeaways", [])
        if isinstance(raw_takeaways, str):
            # Older models may still return a single string
            takeaways_md = raw_takeaways.strip()
        elif isinstance(raw_takeaways, list):
            bullets = [str(t).strip() for t in raw_takeaways if str(t).strip()]
            takeaways_md = "\n".join(f"- {b}" for b in bullets)
    except Exception as e:
        # Compose failed — still ship the walkthrough sections.
        # The user gets a summary without Overview/Takeaways rather than a crash.
        print(
            f"[analyze] WARNING: compose step failed "
            f"({type(e).__name__}); skipping overview and takeaways"
        )
        print(f"[analyze]   error: {str(e)[:200]}")

    parts: list[str] = []
    if overview:
        parts.append(f"## Overview\n\n{overview}")
    parts.append("## Detailed Walkthrough")
    for p in partials:
        parts.append(p["walkthrough_sections"])
    if takeaways_md:
        parts.append(f"## Key Takeaways\n\n{takeaways_md}")
    final_summary = "\n\n".join(parts)

    deduped = _dedupe_moments(all_moments, transcript.duration)
    marker_count = len(re.findall(r"\[\[IMAGE:", final_summary))
    print(
        f"[analyze] {len(deduped)} key moments, "
        f"{marker_count} image markers, "
        f"{len(final_summary):,} char summary"
    )

    return Analysis(
        summary=final_summary,
        themes=all_themes[:6],
        key_moments=deduped,
    )


def _analyze_chunk_recursive(
    chunk: Transcript,
    provider: LLMProvider,
    chunk_index: int,
    split_depth: int,
    retry: int,
) -> list[dict[str, Any]]:
    """Analyze one chunk. Retries once on schema errors; splits on 413."""
    try:
        raw = provider.generate_json(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=_build_chunk_prompt(chunk, chunk_index),
            schema=CHUNK_ANALYSIS_SCHEMA,
            max_tokens=CHUNK_MAX_TOKENS,
        )
        return [_validate_chunk(raw, chunk)]
    except Exception as e:
        # --- 413 / too large: split into two halves and retry each ---
        if _is_too_large_error(e):
            if split_depth >= 3 or len(chunk.segments) < 20:
                print(f"[analyze] WARNING: cannot split further (depth={split_depth})")
                raise
            mid = len(chunk.segments) // 2
            left = Transcript(
                segments=chunk.segments[:mid],
                language=chunk.language,
                duration=chunk.segments[mid - 1].end - chunk.segments[0].start,
            )
            right = Transcript(
                segments=chunk.segments[mid:],
                language=chunk.language,
                duration=chunk.segments[-1].end - chunk.segments[mid].start,
            )
            print(
                f"[analyze] chunk too large (depth {split_depth}), "
                f"splitting into 2: {len(left.segments)}+{len(right.segments)} segments"
            )
            return (
                _analyze_chunk_recursive(left, provider, chunk_index, split_depth + 1, 0)
                + _analyze_chunk_recursive(right, provider, chunk_index, split_depth + 1, 0)
            )

        # --- 400 JSON validation: try to salvage, then retry, then split ---
        if _is_json_validation_error(e):
            # Attempt 1: salvage the model's raw output from the error body
            salvaged = _salvage_failed_generation(e)
            if salvaged is not None:
                try:
                    print(f"[analyze] salvaged schema-invalid JSON for chunk {chunk_index}")
                    return [_validate_chunk(salvaged, chunk)]
                except Exception:
                    pass

            # Attempt 2: retry the same chunk once (usually fixes one-off typos)
            if retry < 1:
                print(
                    f"[analyze] chunk {chunk_index} failed schema validation, "
                    f"retrying (retry {retry + 1})"
                )
                return _analyze_chunk_recursive(
                    chunk, provider, chunk_index, split_depth, retry + 1
                )

            # Attempt 3: split (smaller chunk = less to get wrong)
            if split_depth >= 2 or len(chunk.segments) < 20:
                print(
                    f"[analyze] WARNING: chunk {chunk_index} keeps failing "
                    f"schema validation; giving up"
                )
                raise
            mid = len(chunk.segments) // 2
            left = Transcript(
                segments=chunk.segments[:mid],
                language=chunk.language,
                duration=chunk.segments[mid - 1].end - chunk.segments[0].start,
            )
            right = Transcript(
                segments=chunk.segments[mid:],
                language=chunk.language,
                duration=chunk.segments[-1].end - chunk.segments[mid].start,
            )
            print(
                f"[analyze] chunk {chunk_index} failed again, "
                f"splitting into 2: {len(left.segments)}+{len(right.segments)} segments"
            )
            return (
                _analyze_chunk_recursive(left, provider, chunk_index, split_depth + 1, 0)
                + _analyze_chunk_recursive(right, provider, chunk_index, split_depth + 1, 0)
            )

        raise


def _is_too_large_error(e: Exception) -> bool:
    msg = str(e).lower()
    if "request too large" in msg or "too large" in msg:
        return True
    if "requested" in msg and "limit" in msg and "tokens" in msg:
        return True
    if getattr(e, "status_code", None) == 413:
        return True
    return False


def _is_json_validation_error(e: Exception) -> bool:
    msg = str(e).lower()
    return (
        "json_validate_failed" in msg
        or "does not match the expected schema" in msg
        or "failed_generation" in msg
    )


def _salvage_failed_generation(e: Exception) -> dict[str, Any] | None:
    """Extract the model's raw response from a Groq 400 error and try to fix common typos.

    Groq embeds `failed_generation` in the error body. If we can pull it out and
    repair the specific violation (e.g., leading dot on a key), we keep the content
    the model already produced.
    """
    raw: str | None = None

    # Groq SDK usually exposes the parsed error body
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            fg = err.get("failed_generation")
            if isinstance(fg, str):
                raw = fg

    # Fall back to regex on the stringified exception
    if raw is None:
        match = re.search(
            r"'failed_generation':\s*'(.*?)'(?:,\s*'type'|\}\})",
            str(e),
            re.DOTALL,
        )
        if match:
            try:
                raw = match.group(1).encode().decode("unicode_escape")
            except Exception:
                raw = match.group(1)

    if not raw:
        return None

    # Direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Repair: strip leading dots from object keys (".reason" → "reason")
    repaired = re.sub(r'"\.([a-zA-Z_][a-zA-Z0-9_]*)"\s*:', r'"\1":', raw)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return None


def _build_chunk_prompt(chunk: Transcript, index: int) -> str:
    body = chunk.as_prompt()
    start_ts = chunk.segments[0].start if chunk.segments else 0
    end_ts = chunk.segments[-1].end if chunk.segments else 0
    return f"""Analyze this transcript chunk from a longer video.

This is chunk {index}, covering {format_ts(start_ts)} to {format_ts(end_ts)}.
Produce ONLY walkthrough sections for THIS chunk — no Overview, no Takeaways.

## WALKTHROUGH SECTIONS

For each concept or step:
- `## Section Title` heading
- 1-2 sentence explanation
- Specific examples (variable names, numbers, function names)
- Preserve technical terms verbatim

## INLINE IMAGE MARKERS — MANDATORY

One marker per visual concept, minimum 2 per chunk.

Format, with the timestamp in seconds as in the transcript:  [[IMAGE: 618.0]]

The value MUST exactly match a timestamp from your key_moments list.
Place each marker on its own line, on its own paragraph.

## THEMES

3-6 short topic labels for this chunk.

## KEY MOMENTS

Every visual moment in this chunk. Each transcript line starts with its time in
[seconds] from the start of the video; this chunk covers {start_ts:.0f} to {end_ts:.0f}.

- timestamp: seconds, between {start_ts:.0f} and {end_ts:.0f}
- title: 3-8 word label
- reason: what you think is on screen
- cue_strength: "strong" | "weak" | "implied"

TRANSCRIPT:
{body}"""


def _build_compose_prompt(partials: list[dict[str, Any]], video_duration: float) -> str:
    sections_blob = [
        f"### Chunk {i + 1}\n{p['walkthrough_sections']}"
        for i, p in enumerate(partials)
    ]
    joined = "\n\n".join(sections_blob)
    return f"""Compose an Overview and Key Takeaways for this {format_ts(video_duration)} video.

Read the walkthrough sections below. Produce ONLY:

1. **overview** — 2-3 sentences on what the video teaches and who it's for
2. **key_takeaways** — 3-5 bullet points a viewer should remember

Do NOT repeat walkthrough content. No [[IMAGE:]] markers — prose only.

WALKTHROUGH SECTIONS:
{joined}"""


# --- Chunking ---


def _split_into_chunks(
    transcript: Transcript, target_chars: int, line_seconds: float = 0
) -> list[Transcript]:
    segments = transcript.segments
    if not segments:
        return [transcript]

    # Measured on the text actually sent, then applied per segment.
    raw_chars = sum(len(s.text) + 20 for s in segments)
    actual_chars = len(transcript.as_prompt(line_seconds))
    if actual_chars <= target_chars:
        return [transcript]
    target_chars = int(target_chars * raw_chars / actual_chars)

    chunks: list[Transcript] = []
    current: list[TranscriptSegment] = []
    current_chars = 0

    for seg in segments:
        seg_len = len(seg.text) + 20
        if current_chars + seg_len > target_chars and current:
            chunks.append(
                Transcript(
                    segments=current,
                    language=transcript.language,
                    duration=current[-1].end - current[0].start,
                )
            )
            overlap_start = current[-1].end - CHUNK_OVERLAP_SECONDS
            overlap = [s for s in current if s.start >= overlap_start]
            current = overlap + [seg]
            current_chars = sum(len(s.text) + 20 for s in current)
        else:
            current.append(seg)
            current_chars += seg_len

    if current:
        chunks.append(
            Transcript(
                segments=current,
                language=transcript.language,
                duration=current[-1].end - current[0].start,
            )
        )

    return chunks


# --- Validation helpers ---


def _validate_full(data: dict[str, Any], transcript: Transcript) -> Analysis:
    summary = str(data.get("summary", "")).strip()
    if not summary:
        raise ValueError("LLM returned no summary")
    themes = [str(t)[:60] for t in (data.get("themes") or []) if isinstance(t, str)][:6]
    moments = _parse_moments(data.get("key_moments"), transcript.duration)
    marker_count = len(re.findall(r"\[\[IMAGE:", summary))
    print(f"[analyze] {len(moments)} key moments, {marker_count} image markers")
    return Analysis(summary=summary, themes=themes, key_moments=moments)


def _validate_chunk(data: dict[str, Any], chunk: Transcript) -> dict[str, Any]:
    sections = str(data.get("walkthrough_sections", "")).strip()
    if not sections:
        raise ValueError("LLM returned empty walkthrough for chunk")
    themes = [str(t)[:60] for t in (data.get("themes") or []) if isinstance(t, str)][:6]
    max_ts = chunk.segments[-1].end if chunk.segments else 0
    moments = _parse_moments(data.get("key_moments"), max_ts)
    return {"walkthrough_sections": sections, "themes": themes, "moments": moments}


def _parse_moments(raw_list: Any, max_ts: float) -> list[KeyMoment]:
    moments: list[KeyMoment] = []
    seen: list[float] = []
    for m in raw_list or []:
        if not isinstance(m, dict):
            continue
        try:
            ts = float(m.get("timestamp", -1))
        except (TypeError, ValueError):
            continue
        if ts < 0 or ts > max_ts:
            continue
        if any(abs(ts - prev) < 2.0 for prev in seen):
            continue
        moments.append(
            KeyMoment(
                timestamp=ts,
                title=str(m.get("title", "Untitled"))[:120],
                reason=str(m.get("reason", ""))[:300],
                cue_strength=m.get("cue_strength", "weak"),
            )
        )
        seen.append(ts)
    moments.sort(key=lambda m: m.timestamp)
    return moments


def _dedupe_moments(moments: list[KeyMoment], max_ts: float) -> list[KeyMoment]:
    deduped: list[KeyMoment] = []
    for m in sorted(moments, key=lambda x: x.timestamp):
        if m.timestamp < 0 or m.timestamp > max_ts:
            continue
        if any(abs(m.timestamp - d.timestamp) < 2.0 for d in deduped):
            continue
        deduped.append(m)
    return deduped
