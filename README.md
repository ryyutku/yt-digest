# yt-digest

**Turn any YouTube video into a structured study document — summary, transcript, and verified screenshots in one PDF.**

`yt-digest` downloads a video's audio, transcribes it with Whisper, asks an LLM to summarize it and mark the visual moments that matter, then uses a vision model to verify those moments before embedding them as inline screenshots. The output is a `.docx` and `.pdf` you can actually study from — with clickable timestamps that jump back to the exact second in the video.

Works on any video. No caption dependency. Bring your own LLM, your own API key, your own model — or run everything locally with Ollama.

```bash
pip install yt-digest
yt-digest "https://www.youtube.com/watch?v=..."
```

Output lands in `./output/` as both `.docx` and `.pdf`.

Just want the gist? This prints a short summary in seconds:

```bash
yt-digest "https://www.youtube.com/watch?v=..." --quick
```

Prefer a window? Run `yt-digest-gui`, or use the [Windows app](#windows-app).

## Table of Contents

- [What it produces](#what-it-produces)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Configuration](#configuration)
- [LLM providers](#llm-providers)
- [VLM providers](#vlm-providers)
- [Whisper](#whisper)
- [Output and caching](#output-and-caching)
- [Command line](#command-line)
- [Desktop app](#desktop-app)
- [Windows app](#windows-app)
- [Use as an MCP plugin](#use-as-an-mcp-plugin)
- [Use as a Python library](#use-as-a-python-library)
- [Caching and disk usage](#caching-and-disk-usage)
- [Troubleshooting](#troubleshooting)
- [Legal](#legal)
- [License](#license)

---

## What it produces

Each run generates a document with four sections:

**Summary** — an overview plus a detailed, section-by-section walkthrough of the video, written in markdown and rendered as formatted headings and bullets.

**Key moments** — clickable timestamps linked to the exact second in the video.

**Verified screenshots** — images of code, charts, diagrams, and slides embedded inline where the summary discusses them, each captioned by a vision model.

**Full transcript** — every line with a timestamp, also clickable.

Plus metadata: source URL, duration, detected language, and topic themes.

---

## Requirements

### Python

Python 3.10 or newer.

### System tools

| Tool | Why it's needed | Install |
|---|---|---|
| Deno | JavaScript runtime required by yt-dlp for YouTube challenge solving | `winget install deno` (Windows) · `brew install deno` (macOS) · `curl -fsSL https://deno.land/install.sh \| sh` (Linux) |
| CUDA 12 runtime (optional, GPU only) | Faster Whisper transcription | `pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12` |

### Verify installations

```bash
deno --version     # any version works
```

FFmpeg is not needed.

---

## Quick start

### 1. Install

```bash
pip install yt-digest
```

### 2. Get a free API key

The default configuration uses Groq, which has a generous free tier:

1. Go to https://console.groq.com/keys
2. Sign up (no credit card required).
3. Create an API key — it starts with `gsk_`.
4. Copy it.

### 3. Create a `.env` file

In the directory where you'll run yt-digest, create a file named `.env` with:

```env
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=gsk_your_key_here

VLM_PROVIDER=groq
VLM_MODEL=qwen/qwen3.8-27b
VLM_API_KEY=gsk_your_key_here
```

### 4. Run

```bash
yt-digest "https://www.youtube.com/watch?v=VIDEO_ID"
```

The first run downloads the Whisper model (~1.6 GB for large-v3-turbo). This happens once — subsequent runs load from cache.

---

## How it works

```text
YouTube URL
    │
    ├─▶ audio ─▶ faster-whisper ─▶ LLM      summary + candidate key moments
    │            (the model loads while the audio downloads)
    │
    ├─▶ 720p video ─▶ keyframe scan         timestamps of visual changes
    │            (runs at the same time as the row above)
    │
    ├─▶ align ─▶ frames ─▶ filter ─▶ VLM    keep / discard / caption
    │            (blank and repeated pictures never reach the VLM)
    │
    └─▶ python-docx                         .docx + .pdf
```

**Why read three frames per moment?** The speaker says "here's the code" a few seconds before it appears. Three frames cover that window, and the most detailed one is sent to the vision model.

**Quick mode** uses the video's own captions when it has them and makes one short LLM call. It falls back to Whisper when there are no captions.

---

## Configuration

All settings go in a `.env` file in the directory where you run yt-digest, or in `yt-digest/.env` in your home folder to use them everywhere. Relative folders such as `./cache` are relative to the `.env` file. Values are read on startup; CLI flags override them per-run without changing the file.

### LLM providers (transcript analysis)

The LLM reads the transcript and produces the summary plus candidate key moments. Any of these works:

| Provider | `LLM_PROVIDER` | Free tier | Notes |
|---|---|---|---|
| Groq | `groq` | ✅ generous | Recommended default. Fastest inference available. |
| Anthropic Claude | `anthropic` | ❌ paid | Strongest summarization quality |
| Google Gemini | `gemini` | ✅ limited | Good balance |
| OpenAI / compatible | `openai-compat` | varies | OpenAI, Together, Fireworks, LM Studio, vLLM, LocalAI, LiteLLM |
| Ollama | `ollama` | ✅ local | Runs on your hardware, no API key |

#### Groq

```env
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=gsk_...
```

Get a key at https://console.groq.com/keys. Free tier: 1,000 requests/day on the 120B model.

#### Anthropic Claude

```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-opus-5-6
LLM_API_KEY=sk-ant-...
```

Get a key at https://console.anthropic.com/. Paid only. Use claude-sonnet-4-6 for lower cost with similar quality on most videos.

#### Google Gemini

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.8-flash
LLM_API_KEY=AIza...
```

Get a key at https://aistudio.google.com/apikey. Free tier available.

#### OpenAI or any OpenAI-compatible API

```env
LLM_PROVIDER=openai-compat
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
LLM_API_KEY=sk-...
```

Swap LLM_BASE_URL and LLM_MODEL for any provider that implements OpenAI's chat completions spec.

#### LM Studio (local, no API key)

Start LM Studio → Developer tab → Start Server (default port 1234), load a model, then:

```env
LLM_PROVIDER=openai-compat
LLM_BASE_URL=http://localhost:1234/v1
LLM_MODEL=local-model
LLM_API_KEY=not-needed
```

#### Ollama (local, native)

```bash
ollama pull llama3.1:8b
```

```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:8b
LLM_HOST=http://localhost:11434
```

No API key needed. ollama serve runs in the background after install.

---

## VLM providers (screenshot verification)

The VLM looks at the three frames per burst and decides which one (if any) is worth embedding. Must accept image input — not all models do.

Same five providers as above, with VLM_ prefix:

```env
VLM_PROVIDER=groq
VLM_MODEL=qwen/qwen3.8-27b
VLM_API_KEY=gsk_...
```

### Vision-capable models per provider

| Provider | Recommended VLM |
|---|---|
| Groq | `qwen/qwen3.8-27b`, `meta-llama/llama-4-scout-17b-16e-instruct` |
| Anthropic | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5` |
| Gemini | `gemini-3.8-flash`, `gemini-3.8-pro` |
| Ollama | `qwen2.5vl:3b`, `qwen2.5vl:7b`, `llava:7b` |
| LM Studio | any loaded multimodal model |

### Skip screenshots entirely if you don't want to use VLM quota:

```bash
yt-digest "URL" --no-screenshots
```

This produces a text-only document — still includes summary, key moments, and transcript. No VLM cost, no video download, much faster.

---

## Whisper

Controls the transcription backend. Every stage uses faster-whisper for now; more backends are planned.

```env
TRANSCRIBE_PROVIDER=faster-whisper
WHISPER_MODEL=large-v3-turbo
WHISPER_DEVICE=cuda
WHISPER_COMPUTE_TYPE=float16
```

### Configuration options

| Variable | Default | Options |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | tiny, base, small, medium, large-v3, large-v3-turbo |
| `WHISPER_DEVICE` | `auto` | auto (GPU if usable, else CPU), cuda, cpu |
| `WHISPER_COMPUTE_TYPE` | `auto` | auto, float16 (GPU), int8 (CPU or low VRAM) |
| `PREFER_CAPTIONS` | `false` | true uses YouTube captions for full documents too: faster, less accurate |

### Model selection guide

| Model | Size | Speed (RTF on RTX 3060) | Use case |
|---|---|---|---|
| large-v3-turbo | 1.6 GB | ~50× | Default. Best speed/quality tradeoff |
| large-v3 | 3.0 GB | ~2.5× | When accuracy on technical jargon matters more than speed |
| medium | 1.5 GB | ~30× | Low VRAM (4–6 GB), still good quality |
| small / base / tiny | <1 GB | 100×+ | Testing, or very low-end hardware |

### CPU-only

```env
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

Expect ~5–10× slower. A 9-minute video takes ~2 minutes instead of ~20 seconds.

---

## Output and caching

```env
OUTPUT_DIR=./output
CACHE_DIR=./cache
EXPORT_PDF=true
```

### Configuration options

| Variable | Default | Notes |
|---|---|---|
| `OUTPUT_DIR` | `./output` | Where .docx and .pdf are written |
| `CACHE_DIR` | `./cache` | Audio, video, frames, and API responses |
| `EXPORT_PDF` | `true` | Requires Microsoft Word (Windows) or LibreOffice |

### Speed and limits

| Variable | Default | Notes |
|---|---|---|
| `MAX_FRAME_CHECKS` | `40` | Most frames sent to the vision model per video. `0` = no limit |
| `VLM_WORKERS` | by provider | Parallel image requests (1 for Ollama, otherwise 4) |
| `ANALYZE_WORKERS` | by provider | Parallel text requests for long videos (1 for Groq and Ollama, otherwise 4) |

Set EXPORT_PDF=false if you don't have Word or LibreOffice. You still get a .docx.

---

## Command line

```bash
yt-digest <url> [options]
```

### Available arguments

| Flag | What it does |
|---|---|
| `-o`, `--output PATH` | Output directory for this run (overrides OUTPUT_DIR) |
| `-q`, `--quick` | Short summary only: captions if available, no screenshots or PDF |
| `--captions` | Use YouTube captions instead of Whisper when available |
| `--refresh` | Ignore the cached transcript and summary |
| `--no-screenshots` | Skip video download, capture, and VLM verification (fastest) |
| `--whisper-model TEXT` | Override WHISPER_MODEL for this run |
| `--llm-provider TEXT` | Override LLM_PROVIDER for this run |
| `--llm-model TEXT` | Override LLM_MODEL for this run |
| `--vlm-provider TEXT` | Override VLM_PROVIDER for this run |
| `--vlm-model TEXT` | Override VLM_MODEL for this run |
| `--version` | Print version and exit |

### Examples

**Generate a text-only study guide (fast, no VLM quota):**

```bash
yt-digest "https://youtube.com/watch?v=..." --no-screenshots
```

**Try a different LLM without editing .env:**

```bash
yt-digest "https://youtube.com/watch?v=..." --llm-provider ollama --llm-model llama3.1:8b
```

**Output to a specific folder:**

```bash
yt-digest "https://youtube.com/watch?v=..." -o ./my-notes
```

---

## Desktop app

```bash
yt-digest-gui
```

Paste a link, choose **Quick summary** or **Full document**, and read the result in the window. The summary appears as soon as it is ready, while screenshots are still being checked. Past digests are kept in the Library. Under Settings, add a key for each service you use, then choose the provider and model for summaries and for screenshots. Test connection checks each one.

Settings are stored in `.yt-digest-gui.json` in your home folder. On Windows, API keys are encrypted with your Windows account. On macOS and Linux they are saved as plain text.

---

## Windows app

Build a version that runs without Python installed:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
```

The script sets up its own environment in `.venv-build`. The first build downloads the dependencies and can take half an hour. It runs at low priority, so other programs come first.

This creates `dist-exe\yt-digest\` with `YT Digest.exe` (the app), `yt-digest.exe` (command line) and `yt-digest-mcp.exe` (MCP server). Keep the files in that folder together. Add `-CpuOnly` to leave out the NVIDIA libraries and make it much smaller.

The packaged app saves to `yt-digest\` in your home folder and reads a `.env` placed next to the .exe or in that folder. Deno is still needed for downloads.

---

## Use as an MCP plugin

yt-digest ships an MCP server with two tools: summarize_video returns a quick summary as text, and digest_video makes the full document. Once registered with an MCP-capable client, you can ask the client to generate a study guide and it will run yt-digest for you, then read the resulting PDF and teach from it.

yt-digest runs on your machine and has no server of its own. The transcript, and any screenshots being checked, are sent to the providers you choose. With Ollama for both, they stay on your machine.

MCP clients start the server from their own folder, so it can't see a `.env` in your project. Put your settings in `yt-digest/.env` in your home folder (`C:\Users\you\yt-digest\.env` on Windows), or pass them in the client's config as shown below. Documents are saved to `yt-digest/output` in your home folder unless you set `OUTPUT_DIR`.

### Claude Desktop

Edit `claude_desktop_config.json`:

**Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

**macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`

**Linux:** `~/.config/Claude/claude_desktop_config.json`

Add:

```json
{
  "mcpServers": {
    "yt-digest": {
      "command": "yt-digest-mcp",
      "env": {
        "LLM_PROVIDER": "groq",
        "LLM_API_KEY": "your-key"
      }
    }
  }
}
```

Leave out `env` if you use the home folder `.env`. If the client can't find `yt-digest-mcp`, give its full path (`where yt-digest-mcp` on Windows, `which yt-digest-mcp` elsewhere). With the Windows app, use the path to `yt-digest-mcp.exe`.

Restart Claude Desktop. The MCP tools icon appears in the chat input. Then:

> "Use yt-digest to generate a study guide from this video and quiz me on it: https://www.youtube.com/watch?v=..."

### Gemini CLI

```bash
gemini mcp add yt-digest --command "yt-digest-mcp" --scope user
```

Then:

> "Generate a study guide for this video with yt-digest, then explain the hardest concept: https://..."

### Cursor and other MCP clients

Same pattern — the command is yt-digest-mcp. Configure the client per its MCP documentation. Cursor reads .cursor/mcp.json in the project folder, or a global config in your home directory.

### What the tool does

| Property | Value |
|---|---|
| Tools | `summarize_video`, `digest_video` |
| Input | `{ "url": "https://youtube.com/watch?v=..." }` |
| Output | The summary as markdown, or the absolute path to the generated PDF |

The LLM client decides when to call it. You can ask for a summary, request it as a prelude to a deeper conversation, or just paste a URL and say "make this into a study guide."

---

## Use as a Python library

```python
from yt_digest.pipeline import run

result, docx_path = run("https://www.youtube.com/watch?v=VIDEO_ID")

print(result.analysis.summary)
print(f"{len(result.screenshots)} screenshots verified")
print(f"Saved to {docx_path}")
```

The returned DigestResult object contains everything: the transcript, the analysis (summary, themes, key moments), and the verified screenshots.

### Inject a custom provider

Any class with the right method can be plugged in — no inheritance, no registration:

```python
from yt_digest.pipeline import run

class MyCustomLLM:
    name = "my-custom"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        max_tokens: int = 8192,
    ) -> dict:
        # call whatever API you want, return the JSON matching `schema`
        return {
            "summary": "...",
            "themes": [...],
            "key_moments": [...],
        }

result, path = run(url, llm_provider=MyCustomLLM())
```

The same pattern works for vlm_provider= and transcriber=.

### Skip screenshots programmatically

```python
result, path = run(url, skip_screenshots=True)
```

### Progress callback

```python
def on_progress(stage: str, fraction: float) -> None:
    print(f"{stage}: {fraction * 100:.0f}%")

result, path = run(url, progress_callback=on_progress)
```

Quick mode, cancelling, and getting the summary before the screenshots are done:

```python
import threading

stop = threading.Event()  # call stop.set() from anywhere to cancel
result, path = run(url, quick=True)
result, path = run(url, cancel_event=stop, on_summary=lambda r: print(r.analysis.summary))
print(result.warnings)  # e.g. screenshot checks that failed
```

Useful for building your own UI around yt-digest — the callback fires for each pipeline stage with a fraction from 0.0 to 1.0.

---

## Caching and disk usage

Every stage caches its output in CACHE_DIR:

```text
cache/
├── audio/             audio tracks (~25 MB per 2-hour video)
├── video_hires/       720p video for scenes and screenshots
├── frames/            3 JPEG frames per candidate
├── transcripts/       transcripts as JSON
├── analysis/          summaries, per model
├── verify/            VLM verdicts, per model
└── digests/           finished digests, shown in the app's Library
```

Re-running the same video costs zero API tokens. Every stage checks the cache first. This means:

- **First run:** full cost.
- **Second run, same video:** near-instant, zero API calls.
- **Change the LLM model only:** only the analysis stage re-runs.
- **Failed requests** are never cached, so running again retries them.

### Clearing the cache

Delete subfolders of cache/ selectively:

```bash
# Clear everything (all videos)
rm -rf cache/

# Clear only video files (keeps transcripts and verification)
rm -rf cache/video_hires/ cache/frames/
```

### Disk usage

`cache/video_hires/` grows fastest. It is safe to delete at any time — the next run downloads what it needs. Version 0.1 also filled `cache/video_lowres/`, which is no longer used and can be deleted.

---

## Troubleshooting

### WARNING: [youtube] No supported JavaScript runtime could be found

yt-dlp requires a JavaScript runtime to solve YouTube's challenges. Install Deno:

**Windows:**

```bash
winget install deno
```

**macOS:**

```bash
brew install deno
```

**Linux:**

```bash
curl -fsSL https://deno.land/install.sh | sh
```

Close and reopen your terminal after installing. Without this, downloads will eventually fail with HTTP Error 403: Forbidden.

### Library cublas64_12.dll is not found or cannot be loaded (Windows, GPU)

faster-whisper's backend (CTranslate2) was compiled against CUDA 12, but modern NVIDIA drivers ship CUDA 13. The CUDA 12 runtime libraries are missing.

```bash
pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12
```

Then copy the DLLs into the ctranslate2 package folder:

```powershell
$site = python -c "import site; print(site.getsitepackages()[0])"
Copy-Item "$site\nvidia\cublas\bin\cublas64_12.dll" "$site\ctranslate2\"
Copy-Item "$site\nvidia\cublas\bin\cublasLt64_12.dll" "$site\ctranslate2\"
Copy-Item "$site\nvidia\cuda_runtime\bin\cudart64_12.dll" "$site\ctranslate2\"
```

Or fall back to CPU (slower but works everywhere):

```env
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

### AuthenticationError: Error code: 401 - Invalid API Key

Your .env has a wrong or expired key. Check that:

- The key doesn't have leading/trailing whitespace (a trailing newline breaks it).
- You're using the right prefix: gsk_ for Groq, sk-ant- for Anthropic, AIza for Gemini, sk- for OpenAI.
- Both LLM_API_KEY and VLM_API_KEY are set correctly (or both fall back to GROQ_API_KEY).

Diagnose:

```bash
python -c "from dotenv import load_dotenv; load_dotenv(); import os; [print(f'{k}: {(os.getenv(k) or \"(not set)\")[:12]}...') for k in ['LLM_API_KEY', 'VLM_API_KEY', 'GROQ_API_KEY']]"
```

If you see gsk_your_key_here — that's the placeholder from .env.example, not a real key.

### Rate limit exceeded or 429 from the LLM/VLM provider

Groq's free tier has a daily token limit (~200,000 tokens on most models). A 9-minute video with screenshots uses ~50,000 tokens. Two videos per day fits comfortably.

Options:

- Wait until the daily reset (usually midnight UTC).
- Switch to a local provider (LLM_PROVIDER=ollama).
- Reduce VLM token usage: use --no-screenshots, or set a smaller VLM_MODEL.
- Use a second free Groq account for higher limits.

The pipeline caches verification results to disk, so re-running the same video after a rate limit costs zero tokens — only the parts that failed will retry.

### PermissionError: [Errno 13] Permission denied on .docx

The output file is open in Word, LibreOffice, or a PDF viewer. Close it and re-run.

### Whisper model download hangs on first run

faster-whisper contacts Hugging Face on every load to check for updates. If your network is slow or blocked, this stalls.

After the first successful download, set:

**Linux/macOS:**

```bash
export HF_HUB_OFFLINE=1
```

**Windows PowerShell:**

```powershell
$env:HF_HUB_OFFLINE = "1"
```

The model loads from local cache without any network call.

### Output is missing screenshots

Common causes:

- --no-screenshots flag was used.
- All VLM verdicts were "discard" (video is a talking-head shot, or has very few visual moments).
- The vision model failed. The app and CLI show a warning with the reason. Very small models such as moondream often give unusable answers; `qwen2.5vl:3b` works well.
- The [[IMAGE: ...]] markers in the summary didn't match any verified screenshot — check the log for [document] X unplaced screenshots → Additional Visuals. If X > 0, those screenshots appear at the end of the document instead of inline.

---

## Legal

yt-digest uses yt-dlp to download videos. How you use it matters:

Downloading your own videos, public-domain content, or content you have explicit permission to download is fine.

Downloading copyrighted content without permission may violate YouTube's Terms of Service and copyright law in your jurisdiction.

yt-digest is a tool. You are responsible for how you use it.

Specifically:

Personal study use of publicly available YouTube videos is the intended use case. Many jurisdictions recognize private, non-commercial study as fair use or its local equivalent. This is not legal advice — consult a lawyer if you're unsure about your situation.

Publishing the resulting summaries as your own content, or redistributing the transcript and screenshots, is a different matter. Don't do that with content you don't have rights to.

Running a hosted service that downloads any video a user requests is the riskiest pattern. Several YouTube summarizer products have received cease-and-desist letters or shut down. If you want to build a product, use the MCP plugin path — that runs on the user's machine with the user's own API keys, which sidesteps most of the legal risk.

---

## License

MIT — see [LICENSE](LICENSE).

You can use `yt-digest` in commercial products, modify it, redistribute it — just keep the copyright notice.