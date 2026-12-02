# src/yt_digest/gui.py

# src/yt_digest/gui.py

"""Desktop GUI for yt-digest.

Run with:  python -m yt_digest.gui
Or via the console script:  yt-digest-gui
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from yt_digest import __version__, config
from yt_digest.pipeline import run

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

SETTINGS_FILE = Path.home() / ".yt-digest-gui.json"
PROVIDERS = ["groq", "anthropic", "gemini", "openai-compat", "ollama"]
DEFAULT_MODELS = {
    "groq": {"llm": "openai/gpt-oss-120b", "vlm": "qwen/qwen3.8-27b"},
    "anthropic": {"llm": "claude-opus-4-6", "vlm": "claude-opus-4-6"},
    "gemini": {"llm": "gemini-3.8-flash", "vlm": "gemini-3.8-flash"},
    "openai-compat": {"llm": "gpt-4o", "vlm": "gpt-4o"},
    "ollama": {"llm": "llama3.1:8b", "vlm": "moondream"},
}
WHISPER_MODELS = ["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]

STAGES = [
    "Downloading audio",
    "Transcribing audio",
    "Analyzing with LLM",
    "Downloading low-res video",
    "Detecting scene changes",
    "Aligning candidates",
    "Downloading 720p segments",
    "Verifying frames with VLM",
    "Writing document",
    "Done",
]


class PipelineCancelled(Exception):
    """Raised inside the worker thread when the user clicks Stop."""
    pass


def _patch_subprocess_popen_silent() -> None:
    """Make every subprocess (yt-dlp, ffmpeg, docx2pdf) launch without a console."""
    if sys.platform != "win32":
        return
    if getattr(subprocess.Popen, "_yt_digest_silent", False):
        return
    if not isinstance(subprocess.Popen, type):
        print("[gui] WARNING: subprocess.Popen is not a class; console windows may flash.")
        return

    _OriginalPopen = subprocess.Popen

    class _SilentPopen(_OriginalPopen):  # type: ignore[misc, valid-type]
        _yt_digest_silent = True

        def __init__(self, *args, **kwargs):
            try:
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = subprocess.SW_HIDE
                kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
                kwargs.setdefault("startupinfo", si)
            except AttributeError:
                pass
            super().__init__(*args, **kwargs)

    subprocess.Popen = _SilentPopen  # type: ignore[assignment]


def load_settings() -> dict:
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_settings(data: dict) -> None:
    try:
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


class QueueWriter:
    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, text: str) -> None:
        if text and text.strip():
            self.q.put(("log", text))

    def flush(self) -> None:
        pass


def build_llm_provider(provider, model, api_key, base_url):
    if provider == "groq":
        from yt_digest.providers.groq_provider import GroqLLMProvider
        return GroqLLMProvider(api_key=api_key, model=model)
    if provider in ("openai-compat", "openai"):
        from yt_digest.providers.openai_compat_provider import OpenAICompatLLMProvider
        return OpenAICompatLLMProvider(api_key=api_key, model=model, base_url=base_url)
    if provider == "ollama":
        from yt_digest.providers.ollama_provider import OllamaLLMProvider
        return OllamaLLMProvider(model=model, host=base_url or "http://localhost:11434")
    if provider == "anthropic":
        from yt_digest.providers.anthropic_provider import AnthropicLLMProvider
        return AnthropicLLMProvider(api_key=api_key, model=model)
    if provider == "gemini":
        from yt_digest.providers.gemini_provider import GeminiLLMProvider
        return GeminiLLMProvider(api_key=api_key, model=model)
    raise ValueError(f"Unknown provider: {provider}")


def build_vlm_provider(provider, model, api_key, base_url):
    if provider == "groq":
        from yt_digest.providers.groq_provider import GroqVLMProvider
        return GroqVLMProvider(api_key=api_key, model=model)
    if provider in ("openai-compat", "openai"):
        from yt_digest.providers.openai_compat_provider import OpenAICompatVLMProvider
        return OpenAICompatVLMProvider(api_key=api_key, model=model, base_url=base_url)
    if provider == "ollama":
        from yt_digest.providers.ollama_provider import OllamaVLMProvider
        return OllamaVLMProvider(model=model, host=base_url or "http://localhost:11434")
    if provider == "anthropic":
        from yt_digest.providers.anthropic_provider import AnthropicVLMProvider
        return AnthropicVLMProvider(api_key=api_key, model=model)
    if provider == "gemini":
        from yt_digest.providers.gemini_provider import GeminiVLMProvider
        return GeminiVLMProvider(api_key=api_key, model=model)
    raise ValueError(f"Unknown provider: {provider}")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"yt-digest v{__version__}")
        self.geometry("900x820")
        self.minsize(780, 700)

        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.settings = load_settings()
        self.start_time: float | None = None
        self.current_stage_idx: int = -1
        self.stage_labels: list[ctk.CTkLabel] = []
        self._stop_flag = threading.Event()

        self._build_ui()
        self._load_saved_values()
        self.after(100, self._poll_queue)
        self.after(500, self._tick_timer)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- UI ----

    def _build_ui(self) -> None:
        outer = ctk.CTkScrollableFrame(self, fg_color="transparent")
        outer.pack(fill="both", expand=True, padx=0, pady=0)
        self._outer = outer

        pad = {"padx": 20, "pady": (0, 10)}

        ctk.CTkLabel(
            outer, text="yt-digest",
            font=ctk.CTkFont(size=24, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(20, 0))
        ctk.CTkLabel(
            outer, text="Turn a YouTube video into a study document.",
            font=ctk.CTkFont(size=12), text_color="gray70",
        ).pack(anchor="w", padx=20, pady=(0, 15))

        ctk.CTkLabel(outer, text="YouTube URL").pack(anchor="w", padx=20)
        self.url_entry = ctk.CTkEntry(
            outer, placeholder_text="https://www.youtube.com/watch?v=...", height=36,
        )
        self.url_entry.pack(fill="x", **pad)

        ctk.CTkLabel(outer, text="Output folder").pack(anchor="w", padx=20)
        row = ctk.CTkFrame(outer, fg_color="transparent")
        row.pack(fill="x", **pad)
        self.out_entry = ctk.CTkEntry(row, height=36)
        self.out_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            row, text="Browse…", width=90, height=36, command=self._pick_output,
        ).pack(side="right")

        ctk.CTkLabel(
            outer, text="LLM provider (transcript analysis)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(10, 4))
        self.llm_provider = self._provider_row(outer, "llm")

        ctk.CTkLabel(outer, text="LLM model").pack(anchor="w", padx=20, pady=(8, 4))
        self.llm_model = ctk.CTkEntry(outer, height=34)
        self.llm_model.pack(fill="x", **pad)

        ctk.CTkLabel(outer, text="LLM API key").pack(anchor="w", padx=20, pady=(0, 4))
        self.llm_key = ctk.CTkEntry(outer, height=34, show="•")
        self.llm_key.pack(fill="x", **pad)

        ctk.CTkLabel(
            outer, text="VLM provider (screenshot verification)",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(10, 4))
        self.vlm_provider = self._provider_row(outer, "vlm")

        ctk.CTkLabel(outer, text="VLM model").pack(anchor="w", padx=20, pady=(8, 4))
        self.vlm_model = ctk.CTkEntry(outer, height=34)
        self.vlm_model.pack(fill="x", **pad)

        ctk.CTkLabel(outer, text="VLM API key").pack(anchor="w", padx=20, pady=(0, 4))
        self.vlm_key = ctk.CTkEntry(outer, height=34, show="•")
        self.vlm_key.pack(fill="x", **pad)

        opts = ctk.CTkFrame(outer, fg_color="transparent")
        opts.pack(fill="x", padx=20, pady=(10, 6))
        ctk.CTkLabel(opts, text="Whisper model").pack(side="left", padx=(0, 8))
        self.whisper = ctk.CTkOptionMenu(opts, values=WHISPER_MODELS, width=180)
        self.whisper.pack(side="left", padx=(0, 20))
        self.no_screens = ctk.CTkCheckBox(opts, text="Skip screenshots (faster)")
        self.no_screens.pack(side="left")

        actions = ctk.CTkFrame(outer, fg_color="transparent")
        actions.pack(fill="x", padx=20, pady=(14, 6))

        self.start_btn = ctk.CTkButton(
            actions, text="Start", height=40,
            font=ctk.CTkFont(size=14, weight="bold"), command=self._on_start,
        )
        self.start_btn.pack(side="left", padx=(0, 8), fill="x", expand=True)

        self.stop_btn = ctk.CTkButton(
            actions, text="Stop", height=40, width=100,
            fg_color="#DC2626", hover_color="#B91C1C",
            state="disabled", command=self._on_stop,
        )
        self.stop_btn.pack(side="left", padx=(0, 8))

        self.open_btn = ctk.CTkButton(
            actions, text="Open output folder", height=40, width=170,
            fg_color="gray40", hover_color="gray30", command=self._on_open_output,
        )
        self.open_btn.pack(side="right")

        prog_frame = ctk.CTkFrame(outer, fg_color="transparent")
        prog_frame.pack(fill="x", padx=20, pady=(10, 4))

        self.stage_label = ctk.CTkLabel(
            prog_frame, text="Ready",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.stage_label.pack(anchor="w")

        self.progress = ctk.CTkProgressBar(prog_frame, height=14)
        self.progress.pack(fill="x", pady=(8, 4))
        self.progress.set(0)

        self.timer_label = ctk.CTkLabel(
            prog_frame, text="",
            font=ctk.CTkFont(size=12), text_color="gray70",
        )
        self.timer_label.pack(anchor="w")

        stages_frame = ctk.CTkFrame(outer)
        stages_frame.pack(fill="x", padx=20, pady=(10, 6))
        ctk.CTkLabel(
            stages_frame, text="Pipeline stages",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(8, 4))

        for stage_name in STAGES:
            lbl = ctk.CTkLabel(
                stages_frame, text=f"○  {stage_name}",
                font=ctk.CTkFont(family="Consolas", size=11),
                anchor="w",
            )
            lbl.pack(fill="x", padx=14, pady=1)
            self.stage_labels.append(lbl)

        log_header = ctk.CTkFrame(outer, fg_color="transparent")
        log_header.pack(fill="x", padx=20, pady=(10, 2))
        ctk.CTkLabel(
            log_header, text="Log",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(side="left")
        self.auto_scroll = ctk.CTkCheckBox(log_header, text="Auto-scroll", width=120)
        self.auto_scroll.select()
        self.auto_scroll.pack(side="right")

        self.log_box = ctk.CTkTextbox(
            outer, height=180, font=ctk.CTkFont(family="Consolas", size=11),
            wrap="word",
        )
        self.log_box.pack(fill="both", expand=True, padx=20, pady=(0, 16))
        self.log_box.configure(state="disabled")

    def _provider_row(self, parent, prefix: str) -> ctk.CTkOptionMenu:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=20)
        menu = ctk.CTkOptionMenu(
            row, values=PROVIDERS, width=180,
            command=lambda v, p=prefix: self._on_provider_change(p, v),
        )
        menu.pack(side="left")
        menu.set(PROVIDERS[0])
        return menu

    # ---- settings ----

    def _load_saved_values(self) -> None:
        s = self.settings
        if not s:
            self.out_entry.insert(0, str(Path.cwd() / "output"))
            self.llm_provider.set("groq")
            self.vlm_provider.set("groq")
            self.llm_model.insert(0, DEFAULT_MODELS["groq"]["llm"])
            self.vlm_model.insert(0, DEFAULT_MODELS["groq"]["vlm"])
            self.llm_key.insert(0, config.LLM_API_KEY or "")
            self.vlm_key.insert(0, config.VLM_API_KEY or "")
            self.whisper.set(config.WHISPER_MODEL or "large-v3-turbo")
            return
        self.out_entry.insert(0, s.get("output_dir", str(Path.cwd() / "output")))
        self.llm_provider.set(s.get("llm_provider", "groq"))
        self.vlm_provider.set(s.get("vlm_provider", "groq"))
        self.llm_model.insert(0, s.get("llm_model", DEFAULT_MODELS["groq"]["llm"]))
        self.vlm_model.insert(0, s.get("vlm_model", DEFAULT_MODELS["groq"]["vlm"]))
        self.llm_key.insert(0, s.get("llm_key", config.LLM_API_KEY or ""))
        self.vlm_key.insert(0, s.get("vlm_key", config.VLM_API_KEY or ""))
        self.whisper.set(s.get("whisper_model", "large-v3-turbo"))
        if s.get("no_screenshots"):
            self.no_screens.select()

    def _save_current_settings(self) -> None:
        save_settings({
            "output_dir": self.out_entry.get().strip(),
            "llm_provider": self.llm_provider.get(),
            "llm_model": self.llm_model.get().strip(),
            "llm_key": self.llm_key.get().strip(),
            "vlm_provider": self.vlm_provider.get(),
            "vlm_model": self.vlm_model.get().strip(),
            "vlm_key": self.vlm_key.get().strip(),
            "whisper_model": self.whisper.get(),
            "no_screenshots": bool(self.no_screens.get()),
        })

    # ---- events ----

    def _on_provider_change(self, prefix: str, provider: str) -> None:
        model_entry = self.llm_model if prefix == "llm" else self.vlm_model
        model_entry.delete(0, "end")
        model_entry.insert(0, DEFAULT_MODELS[provider]["llm" if prefix == "llm" else "vlm"])

    def _pick_output(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, path)

    def _on_open_output(self) -> None:
        path = Path(self.out_entry.get().strip())
        if not path.exists():
            messagebox.showwarning("Not found", f"Folder does not exist:\n{path}")
            return
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            ok = messagebox.askyesno(
                "Pipeline running",
                "The pipeline is still running. Close and cancel it? "
                "(partial files are kept in the cache)",
            )
            if not ok:
                return
            self._stop_flag.set()
        self._save_current_settings()
        self.destroy()

    # ---- stop ----

    def _on_stop(self) -> None:
        if not (self.worker and self.worker.is_alive()):
            return
        self._stop_flag.set()
        self.stop_btn.configure(state="disabled", text="Stopping…")
        self.stage_label.configure(text="Cancelling — will stop at next stage boundary…")

    # ---- run ----

    def _progress_callback(self, stage: str, frac: float) -> None:
        """Called by pipeline from worker thread. Check stop flag; raise to cancel."""
        if self._stop_flag.is_set():
            raise PipelineCancelled("Cancelled by user")
        self.q.put(("progress", stage, frac))

    def _on_start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        url = self.url_entry.get().strip()
        if not url:
            messagebox.showerror("Missing URL", "Please paste a YouTube URL.")
            return
        out = self.out_entry.get().strip()
        if not out:
            messagebox.showerror("Missing output", "Please pick an output folder.")
            return
        Path(out).mkdir(parents=True, exist_ok=True)

        self._save_current_settings()

        try:
            llm = build_llm_provider(
                self.llm_provider.get(), self.llm_model.get().strip(),
                self.llm_key.get().strip(), None,
            )
            vlm = build_vlm_provider(
                self.vlm_provider.get(), self.vlm_model.get().strip(),
                self.vlm_key.get().strip(), None,
            )
        except Exception as e:
            messagebox.showerror("Provider error", str(e))
            return

        os.environ["OUTPUT_DIR"] = out
        config.OUTPUT_DIR = Path(out)
        os.environ["WHISPER_MODEL"] = self.whisper.get()
        config.WHISPER_MODEL = self.whisper.get()

        skip = bool(self.no_screens.get())

        self._stop_flag.clear()
        self.start_btn.configure(state="disabled", text="Running…")
        self.stop_btn.configure(state="normal", text="Stop")
        self.progress.set(0)
        self.stage_label.configure(text="Starting…")
        self.timer_label.configure(text="")
        self._log_clear()
        self._reset_stages()

        _patch_subprocess_popen_silent()

        self.start_time = time.time()
        self.worker = threading.Thread(
            target=self._run_pipeline, args=(url, llm, vlm, skip), daemon=True,
        )
        self.worker.start()

    def _run_pipeline(self, url, llm, vlm, skip) -> None:
        writer = QueueWriter(self.q)
        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                result, path = run(
                    url,
                    progress_callback=self._progress_callback,
                    skip_screenshots=skip,
                    llm_provider=llm,
                    vlm_provider=vlm,
                )
            self.q.put(("done", result, path))
        except PipelineCancelled:
            self.q.put(("cancelled", None))
        except Exception as e:
            tb = traceback.format_exc()
            self.q.put(("error", f"{type(e).__name__}: {e}\n\n{tb}"))

    # ---- queue poll ----

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._log_append(msg[1])
                elif kind == "progress":
                    _, stage, frac = msg
                    self._on_progress(stage, frac)
                elif kind == "done":
                    _, result, path = msg
                    self._on_done(result, path)
                elif kind == "cancelled":
                    self._on_cancelled()
                elif kind == "error":
                    self._on_error(msg[1])
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _tick_timer(self) -> None:
        if self.start_time is not None and self.worker and self.worker.is_alive():
            self._refresh_timer()
        self.after(500, self._tick_timer)

    def _refresh_timer(self) -> None:
        if self.start_time is None:
            return
        elapsed = time.time() - self.start_time
        em, es = divmod(int(elapsed), 60)
        frac = self.progress.get()
        if 0.03 < frac < 0.99:
            eta = elapsed * (1 - frac) / frac
            rm, rs = divmod(int(eta), 60)
            self.timer_label.configure(
                text=f"Elapsed {em:02d}:{es:02d}  ·  ~{rm:02d}:{rs:02d} remaining"
            )
        else:
            self.timer_label.configure(text=f"Elapsed {em:02d}:{es:02d}")

    def _on_progress(self, stage: str, frac: float) -> None:
        self.progress.set(frac)
        self.stage_label.configure(text=stage)

        idx = self._stage_index(stage)
        if idx != self.current_stage_idx and idx >= 0:
            self.current_stage_idx = idx
            for i, lbl in enumerate(self.stage_labels):
                name = STAGES[i]
                if i < idx:
                    lbl.configure(text=f"✓  {name}", text_color="gray60")
                elif i == idx:
                    lbl.configure(text=f"→  {name}", text_color=("#3B82F6", "#60A5FA"))
                else:
                    lbl.configure(text=f"○  {name}", text_color="gray50")

        self._refresh_timer()

    def _stage_index(self, stage: str) -> int:
        for i, s in enumerate(STAGES):
            if s.lower() in stage.lower() or stage.lower() in s.lower():
                return i
        aliases = {
            "waiting for video download": "Downloading low-res video",
            "starting": "Downloading audio",
            "cancelling": "Done",
        }
        target = aliases.get(stage.lower())
        if target:
            for i, s in enumerate(STAGES):
                if s == target:
                    return i
        return -1

    def _reset_stages(self) -> None:
        self.current_stage_idx = -1
        for i, lbl in enumerate(self.stage_labels):
            lbl.configure(text=f"○  {STAGES[i]}", text_color="gray50")

    def _on_done(self, result, path: Path) -> None:
        self.start_btn.configure(state="normal", text="Start")
        self.stop_btn.configure(state="disabled", text="Stop")
        self.progress.set(1.0)
        self.stage_label.configure(text="Done")
        for i, lbl in enumerate(self.stage_labels):
            lbl.configure(text=f"✓  {STAGES[i]}", text_color="gray60")
        self._log_append(
            f"\n✓ Saved: {path}\n"
            f"  {len(result.screenshots)} screenshots · {len(result.analysis.key_moments)} key moments\n"
        )
        pdf = path.with_suffix(".pdf")
        if pdf.exists():
            self._log_append(f"✓ PDF:   {pdf}\n")
        self.start_time = None
        self._stop_flag.clear()

    def _on_cancelled(self) -> None:
        self.start_btn.configure(state="normal", text="Start")
        self.stop_btn.configure(state="disabled", text="Stop")
        self.stage_label.configure(text="Cancelled")
        self._log_append(
            "\n⚠ Cancelled by user (stopped at stage boundary — partial files are cached)\n"
        )
        self.start_time = None
        self._stop_flag.clear()

    def _on_error(self, msg: str) -> None:
        self.start_btn.configure(state="normal", text="Start")
        self.stop_btn.configure(state="disabled", text="Stop")
        self.stage_label.configure(text="Failed — see log")
        self._log_append(f"\n✗ {msg}\n")
        messagebox.showerror("Pipeline failed", msg.split("\n")[0])
        self.start_time = None
        self._stop_flag.clear()

    def _log_append(self, text: str) -> None:
        try:
            yview = self.log_box.yview()
            at_bottom = yview[1] > 0.995
        except Exception:
            at_bottom = True
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        if self.auto_scroll.get() and at_bottom:
            self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _log_clear(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")


def main() -> None:
    try:
        app = App()
        app.mainloop()
    except Exception:
        err = traceback.format_exc()
        try:
            from tkinter import Tk
            _root = Tk()
            _root.withdraw()
            messagebox.showerror("yt-digest failed to start", err)
            _root.destroy()
        except Exception:
            try:
                (Path.home() / ".yt-digest-crash.log").write_text(err, encoding="utf-8")
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()