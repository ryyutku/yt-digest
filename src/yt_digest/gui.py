# src/yt_digest/gui.py

"""Desktop GUI for yt-digest.

Run with:  yt-digest-gui   (or python -m yt_digest.gui)
"""
from __future__ import annotations

import base64
import copy
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from yt_digest import __version__, config
from yt_digest.equations import inline_pieces, plain, tidy, to_text
from yt_digest.history import list_digests
from yt_digest.models import DigestResult, format_ts
from yt_digest.pipeline import DigestCancelled, run
from yt_digest.providers import PROVIDERS, make_provider

SETTINGS_FILE = Path.home() / ".yt-digest-gui.json"
ICON = Path(__file__).parent / "assets" / "icon.ico"

# Suggestions only: any model name can be typed. The first is the default.
MODELS = {
    "llm": {
        "groq": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        "anthropic": ["claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-4-6"],
        "gemini": ["gemini-3.8-flash", "gemini-3.8-pro"],
        "openai-compat": ["gpt-4o"],
        "ollama": ["llama3.1:8b"],
    },
    "vlm": {
        "groq": ["qwen/qwen3.8-27b"],
        "anthropic": ["claude-opus-5-6", "claude-haiku-5-5", "claude-opus-4-6"],
        "gemini": ["gemini-3.8-flash"],
        "openai-compat": ["gpt-4o"],
        "ollama": ["qwen2.5vl:3b"],
    },
}
DEFAULT_URLS = {"openai-compat": "https://api.openai.com/v1", "ollama": "http://localhost:11434"}
NAMES = {
    "groq": "Groq",
    "anthropic": "Claude (Anthropic)",
    "gemini": "Gemini (Google)",
    "openai-compat": "OpenAI or compatible",
    "ollama": "Ollama (on this PC, no key)",
}
KEY_PAGES = {
    "groq": "https://console.groq.com/keys",
    "anthropic": "https://platform.claude.com/settings/keys",
    "gemini": "https://aistudio.google.com/apikey",
    "openai-compat": "https://platform.openai.com/api-keys",
}
WHISPER_MODELS = ["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]

QUICK, FULL = "Quick summary", "Full document"
MODE_HINTS = {
    QUICK: "A short summary, usually in under half a minute. Uses the video's captions when it has them.",
    FULL: "A detailed study document with screenshots and the full transcript, as Word and PDF.",
}

# (light, dark)
BG = ("#F6F7F8", "#15171B")
SIDE = ("#ECEEF0", "#1B1E23")
CARD = ("#FFFFFF", "#1F2228")
LINE = ("#D9DDE1", "#30343C")
TEXT = ("#1B1E23", "#E9EBEE")
MUTED = ("#5E6672", "#9BA3AF")
ACCENT = ("#1F8A6B", "#2BA581")
ACCENT_HOVER = ("#19725A", "#238C6D")
DANGER = ("#C0392B", "#D9574A")
HOVER = ("#DFE3E6", "#282C33")


def _silence_child_consoles() -> None:
    """Stop helper programs (deno, PowerShell) flashing a console window."""
    if sys.platform != "win32" or getattr(subprocess.Popen, "_yt_digest_silent", False):
        return
    original = subprocess.Popen

    class SilentPopen(original):  # type: ignore[misc, valid-type]
        _yt_digest_silent = True

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
            super().__init__(*args, **kwargs)

    subprocess.Popen = SilentPopen  # type: ignore[misc]


def _windows_crypt(function: str, data: bytes) -> bytes:
    """Encrypt or decrypt with the signed-in Windows account (DPAPI)."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]

    source = Blob(len(data), ctypes.cast(ctypes.create_string_buffer(data, len(data)),
                                         ctypes.POINTER(ctypes.c_char)))
    result = Blob()
    call = getattr(ctypes.WinDLL("crypt32", use_last_error=True), function)
    if not call(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError(ctypes.get_last_error(), f"{function} failed")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes = [ctypes.c_void_p]
        free(ctypes.cast(result.data, ctypes.c_void_p))


def _lock(key: str) -> str:
    if not key or sys.platform != "win32":
        return key
    return "dpapi:" + base64.b64encode(_windows_crypt("CryptProtectData", key.encode())).decode()


def _unlock(saved: str) -> str:
    if not saved.startswith("dpapi:"):
        return saved
    try:
        return _windows_crypt("CryptUnprotectData", base64.b64decode(saved[6:])).decode()
    except (OSError, ValueError, AttributeError):
        return ""  # saved by another Windows account or PC


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        data["keys"] = {name: _unlock(key) for name, key in data.get("keys", {}).items()}
        return data
    except (OSError, ValueError):
        return {}


def save_settings(data: dict) -> bool:
    try:
        data = {**data, "keys": {name: _lock(key) for name, key in data["keys"].items()}}
        text = json.dumps(data, indent=2)
        partial = SETTINGS_FILE.with_suffix(".tmp")
        partial.write_text(text, encoding="utf-8")
        partial.replace(SETTINGS_FILE)  # never leaves a half-written file
        return True
    except OSError as e:
        print(f"[gui] could not save settings: {e}")
        return False


def _open(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class QueueWriter:
    """File-like object that sends printed text to the UI thread."""

    encoding = "utf-8"

    def __init__(self, q: queue.Queue):
        self.q = q

    def write(self, text: str) -> int:
        if text:
            self.q.put(("log", text))
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _button(parent, text, command, kind="plain", **kw):
    colors = {
        "primary": {"fg_color": ACCENT, "hover_color": ACCENT_HOVER, "text_color": "#FFFFFF"},
        "plain": {"fg_color": "transparent", "hover_color": HOVER, "text_color": TEXT,
                  "border_width": 1, "border_color": LINE},
    }[kind]
    return ctk.CTkButton(
        parent, text=text, command=command, corner_radius=8, **{"height": 36, **colors, **kw}
    )


def _entry(parent, **kw):
    return ctk.CTkEntry(
        parent, height=36, corner_radius=8, border_width=1, border_color=LINE,
        fg_color=CARD, text_color=TEXT, **kw,
    )


class ProviderForm:
    """Provider, model and address for one role ("llm" or "vlm")."""

    def __init__(self, app: App, parent, kind: str, title: str, hint: str):
        self.app, self.kind = app, kind
        self.profiles: dict[str, dict] = {}
        card = app.card(parent, title, hint)

        self.provider = ctk.CTkOptionMenu(
            card, values=[NAMES[p] for p in PROVIDERS], command=self._switch, height=36, corner_radius=8,
            fg_color=HOVER, button_color=HOVER, button_hover_color=LINE, text_color=TEXT,
        )
        self.model = ctk.CTkComboBox(
            card, height=36, corner_radius=8, border_width=1, border_color=LINE,
            fg_color=CARD, button_color=LINE, text_color=TEXT,
            command=lambda _v: self._note_model(),
        )
        self.url = _entry(card)

        app.field(card, 0, "Provider", self.provider)
        app.field(card, 1, "Model", self.model)
        self.url_label = app.field(card, 3, "Address", self.url)

        test_row = ctk.CTkFrame(card, fg_color="transparent")
        test_row.grid(row=6, column=1, sticky="ew", padx=(0, 18), pady=(6, 16))
        self.test_btn = _button(test_row, "Test connection", self._test, width=130)
        self.test_btn.pack(side="left")
        self.status = ctk.CTkLabel(
            test_row, text="", text_color=MUTED, wraplength=380, justify="left"
        )
        self.status.pack(side="left", padx=12)
        self.current = PROVIDERS[0]

    def load(self, provider: str, profiles: dict[str, dict]) -> None:
        self.profiles = profiles
        self.current = provider if provider in PROVIDERS else PROVIDERS[0]
        self.provider.set(NAMES[self.current])
        self._fill()

    def _switch(self, name: str) -> None:
        self._remember()
        self.current = next(p for p in PROVIDERS if NAMES[p] == name)
        self._fill()

    def _remember(self) -> None:
        self.profiles[self.current] = {
            "model": self.model.get().strip(),
            "url": self.url.get().strip(),
        }

    def _fill(self) -> None:
        name, saved = self.current, self.profiles.get(self.current, {})
        suggestions = MODELS[self.kind][name]
        self.model.configure(values=suggestions)
        self.model.set(saved.get("model") or suggestions[0])
        self.url.delete(0, "end")
        self.url.insert(0, saved.get("url") or DEFAULT_URLS.get(name, ""))
        self._note_model()
        for w in (self.url_label, self.url):
            w.grid() if name in DEFAULT_URLS else w.grid_remove()
        if name == "ollama":
            self._list_ollama_models(self.url.get().strip())

    def _note_model(self) -> None:
        note = ""
        if self.kind == "vlm" and self.model.get().startswith("moondream"):
            note = "moondream is too small for this and most checks fail. Try qwen2.5vl:3b."
        elif self._key_missing():
            note = f"Add your {NAMES[self.current]} key above."
        self.status.configure(text=note, text_color=DANGER)

    def _key_missing(self) -> bool:
        if self.current == "ollama" or self.app.key(self.current):
            return False
        # Local servers such as LM Studio don't ask for a key.
        return self.current != "openai-compat" or "api.openai.com" in self.url.get()

    def _list_ollama_models(self, host: str) -> None:
        def work() -> None:
            try:
                with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=3) as r:
                    names = [m["name"] for m in json.load(r).get("models", [])]
            except (OSError, ValueError, KeyError):
                return
            if names:
                self.app.q.put(("call", lambda: self.current == "ollama"
                                and self.model.configure(values=names)))
        threading.Thread(target=work, daemon=True).start()

    def values(self) -> dict:
        self._remember()
        return {"provider": self.current, "key": self.app.key(self.current),
                **self.profiles[self.current]}

    def missing(self) -> str | None:
        """What still has to be filled in, or None."""
        v = self.values()
        if not v["model"]:
            return "a model name"
        if self._key_missing():
            return f"an API key for {NAMES[v['provider']]}"
        if v["provider"] == "openai-compat" and not v["url"]:
            return "the address of the API"
        return None

    def _test(self) -> None:
        missing = self.missing()
        if missing:
            self.status.configure(text=f"Enter {missing} first.", text_color=DANGER)
            return
        v = self.values()
        self.test_btn.configure(state="disabled")
        self.status.configure(text="Testing… a local model can take a minute to load.",
                              text_color=MUTED)

        def work() -> None:
            schema = {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            }
            started = time.perf_counter()
            try:
                engine = make_provider(self.kind, v["provider"], v["model"], v["key"], v["url"])
                ask = 'Return JSON: {"answer": "ok"}'
                if self.kind == "llm":
                    engine.generate_json("You return JSON only.", ask, schema, max_tokens=200)
                else:
                    from yt_digest.verify import PROMPT, RESPONSE_SCHEMA
                    engine.classify_burst([_sample_image()], PROMPT, RESPONSE_SCHEMA)
                text, color = f"Works ({time.perf_counter() - started:.1f}s)", ACCENT
            except Exception as e:  # noqa: BLE001 - shown to the user
                text, color = str(e)[:220], DANGER

            def show() -> None:
                self.test_btn.configure(state="normal")
                self.status.configure(text=text, text_color=color)
            self.app.q.put(("call", show))

        threading.Thread(target=work, daemon=True).start()


def _sample_image() -> bytes:
    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 360), "white")
    ImageDraw.Draw(img).text((40, 40), "def add(a, b):\n    return a + b", fill="black")
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.settings = load_settings()
        ctk.set_appearance_mode(self.settings.get("appearance", "System"))
        self.title("yt-digest")
        self.minsize(860, 560)
        self._fit_to_screen(1080, 740)
        if sys.platform == "win32" and ICON.exists():
            self.iconbitmap(str(ICON))

        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel = threading.Event()
        self.started = 0.0
        self.result: DigestResult | None = None
        self.docx: Path | None = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.pages = {
            "New digest": self._build_new(),
            "Library": self._build_library(),
            "Settings": self._build_settings(),
        }
        self._load_values()
        self._saved = self._current_settings()  # opening the app must not rewrite the file
        self.show_page("New digest")
        self._show_empty()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Return>", self._on_return)
        self.after(80, self._poll)
        # yt-dlp is slow to import; have it ready before the first Start.
        threading.Thread(target=lambda: __import__("yt_dlp"), daemon=True).start()

    def _fit_to_screen(self, width: int, height: int) -> None:
        """Centre the window, shrinking it if the screen is small."""
        scale = self._get_window_scaling()
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(width, int(screen_w / scale) - 40)
        height = min(height, int(screen_h / scale) - 110)  # title bar and taskbar
        x = int((screen_w - width * scale) / 2)
        y = max(0, int((screen_h - height * scale) / 2) - 35)
        self.geometry(f"{width}x{height}+{x}+{y}")

    # ---- building blocks ----

    def card(self, parent, title: str, hint: str = "") -> ctk.CTkFrame:
        ctk.CTkLabel(
            parent, text=title, text_color=TEXT, font=ctk.CTkFont(size=15, weight="bold")
        ).pack(anchor="w", pady=(18, 0))
        if hint:
            ctk.CTkLabel(parent, text=hint, text_color=MUTED).pack(anchor="w")
        frame = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=10, border_width=1,
                             border_color=LINE)
        frame.pack(fill="x", pady=(8, 0))
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_columnconfigure(0, minsize=130)
        return frame

    def field(self, card, row: int, label: str, widget) -> ctk.CTkLabel:
        top = 16 if row == 0 else 5
        lbl = ctk.CTkLabel(card, text=label, text_color=MUTED)
        lbl.grid(row=row, column=0, sticky="w", padx=18, pady=(top, 5))
        widget.grid(row=row, column=1, sticky="ew", padx=(0, 18), pady=(top, 5))
        return lbl

    def _switch(self, parent, text: str) -> ctk.CTkSwitch:
        return ctk.CTkSwitch(parent, text=text, text_color=TEXT, progress_color=ACCENT,
                             fg_color=LINE, button_color="#FFFFFF", button_hover_color="#FFFFFF")

    # ---- sidebar ----

    def _build_sidebar(self) -> None:
        side = ctk.CTkFrame(self, width=190, corner_radius=0, fg_color=SIDE)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.grid_rowconfigure(4, weight=1)
        ctk.CTkLabel(
            side, text="yt-digest", text_color=TEXT, font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=20, pady=(24, 20))
        self.nav: dict[str, ctk.CTkButton] = {}
        for i, name in enumerate(("New digest", "Library", "Settings"), 1):
            btn = ctk.CTkButton(
                side, text=name, anchor="w", width=166, height=38, corner_radius=8,
                fg_color="transparent", hover_color=HOVER, text_color=TEXT,
                command=lambda n=name: self.show_page(n),
            )
            btn.grid(row=i, column=0, padx=12, pady=2)
            self.nav[name] = btn
        ctk.CTkLabel(side, text=f"Version {__version__}", text_color=MUTED,
                     font=ctk.CTkFont(size=11)).grid(row=5, column=0, sticky="w", padx=20, pady=16)

    def show_page(self, name: str) -> None:
        self._save()
        for key, page in self.pages.items():
            if key == name:
                page.grid(row=0, column=1, sticky="nsew", padx=28, pady=(20, 20))
            else:
                page.grid_remove()
            self.nav[key].configure(fg_color=HOVER if key == name else "transparent")
        if name == "Library":
            self._fill_library()
        elif name == "New digest":
            self._refresh_notice()

    # ---- new digest page ----

    def _build_new(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(5, weight=1)

        bar = ctk.CTkFrame(page, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self.url = _entry(bar, placeholder_text="Paste a YouTube link")
        self.url.configure(height=44, font=ctk.CTkFont(size=14))
        self.url.grid(row=0, column=0, sticky="ew")
        _button(bar, "Paste", self._paste, width=70, height=44).grid(row=0, column=1, padx=8)
        self.start_btn = _button(bar, "Start", self._start_or_stop, "primary", width=110, height=44,
                                 font=ctk.CTkFont(size=14, weight="bold"))
        self.start_btn.grid(row=0, column=2)

        opts = ctk.CTkFrame(page, fg_color="transparent")
        opts.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.mode = ctk.CTkSegmentedButton(
            opts, values=[QUICK, FULL], command=self._on_mode, height=34, corner_radius=8,
            fg_color=HOVER, unselected_color=HOVER, unselected_hover_color=LINE,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER, text_color=TEXT,
        )
        self.mode.pack(side="left")
        self.screens = self._switch(opts, "Screenshots")
        self.mode_hint = ctk.CTkLabel(page, text="", text_color=MUTED)
        self.mode_hint.grid(row=2, column=0, sticky="w", pady=(6, 0))

        self.notice = ctk.CTkFrame(page, fg_color=CARD, border_width=1, border_color=LINE)
        self.notice_text = ctk.CTkLabel(self.notice, text="", text_color=TEXT)
        self.notice_text.pack(side="left", padx=16, pady=12)
        _button(self.notice, "Open settings", lambda: self.show_page("Settings"),
                width=120).pack(side="right", padx=12)

        self.status = ctk.CTkFrame(page, fg_color="transparent")
        self.status.grid_columnconfigure(0, weight=1)
        self.stage = ctk.CTkLabel(self.status, text="", text_color=TEXT, anchor="w",
                                  justify="left", wraplength=700)
        self.stage.grid(row=0, column=0, sticky="w")
        self.clock = ctk.CTkLabel(self.status, text="", text_color=MUTED)
        self.clock.grid(row=0, column=1, sticky="e")
        self.bar = ctk.CTkProgressBar(self.status, height=6, progress_color=ACCENT, fg_color=LINE)
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        panel = ctk.CTkFrame(page, fg_color=CARD, corner_radius=10, border_width=1,
                             border_color=LINE)
        panel.grid(row=5, column=0, sticky="nsew", pady=(16, 0))
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(1, weight=1)
        self.actions = ctk.CTkFrame(panel, fg_color="transparent")
        self.view_tab = ctk.CTkSegmentedButton(
            self.actions, values=["Summary", "Transcript"], command=lambda _v: self._render(),
            height=32, corner_radius=8, fg_color=HOVER, unselected_color=HOVER,
            unselected_hover_color=LINE, selected_color=CARD, selected_hover_color=CARD,
            text_color=TEXT,
        )
        self.view_tab.set("Summary")
        self.view_tab.pack(side="left")
        self.folder_btn = _button(self.actions, "Show in folder", self._open_folder, width=110, height=32)
        self.folder_btn.pack(side="right")
        self.pdf_btn = _button(self.actions, "Open PDF", self._open_pdf, width=90, height=32)
        self.pdf_btn.pack(side="right", padx=8)
        self.docx_btn = _button(self.actions, "Open Word", lambda: self._open_file(self.docx), width=90, height=32)
        self.docx_btn.pack(side="right")
        self.copy_btn = _button(self.actions, "Copy", self._copy, width=64, height=32)
        self.copy_btn.pack(side="right", padx=8)

        self.view = ctk.CTkTextbox(panel, fg_color="transparent", text_color=TEXT, wrap="word",
                                   font=ctk.CTkFont(size=14))
        self.view.grid(row=1, column=0, sticky="nsew", padx=14, pady=(6, 10))

        self.log_btn = ctk.CTkButton(
            page, text="Show activity log", command=self._toggle_log, width=130, height=26,
            fg_color="transparent", hover_color=HOVER, text_color=MUTED,
        )
        self.log_btn.grid(row=6, column=0, sticky="w", pady=(8, 0))
        self.log = ctk.CTkTextbox(page, height=150, wrap="word", fg_color=CARD, text_color=MUTED,
                                  border_width=1, border_color=LINE,
                                  font=ctk.CTkFont(family="Consolas", size=12))
        self.log.configure(state="disabled")
        return page

    def _on_mode(self, mode: str) -> None:
        self.mode_hint.configure(text=MODE_HINTS[mode])
        if mode == FULL:
            self.screens.pack(side="left", padx=18)
        else:
            self.screens.pack_forget()
        self._refresh_notice()

    def _needs(self) -> str | None:
        missing = self.llm.missing()
        if missing:
            return f"Summaries need {missing}."
        if self.mode.get() == FULL and self.screens.get():
            missing = self.vlm.missing()
            if missing:
                return f"Screenshots need {missing}."
        return None

    def _refresh_notice(self) -> None:
        needs = self._needs()
        if needs:
            self.notice_text.configure(text=needs)
            self.notice.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        else:
            self.notice.grid_remove()

    def _paste(self) -> None:
        try:
            text = self.clipboard_get().strip()
        except Exception:  # noqa: BLE001 - empty clipboard or not text
            return
        self.url.delete(0, "end")
        self.url.insert(0, text.splitlines()[0] if text else "")

    def _toggle_log(self) -> None:
        if self.log.winfo_ismapped():
            self.log.grid_remove()
            self.log_btn.configure(text="Show activity log")
        else:
            self.log.grid(row=7, column=0, sticky="ew", pady=(4, 0))
            self.log_btn.configure(text="Hide activity log")

    # ---- result view ----

    def _show_empty(self) -> None:
        self.actions.grid_remove()
        self._write([("Your summary will appear here.\n", "muted")])

    def _show_result(self, result: DigestResult, docx: Path | None) -> None:
        self.result, self.docx = result, docx
        self.actions.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        self._refresh_actions()
        self.view_tab.set("Summary")
        self._render()

    def _refresh_actions(self) -> None:
        state = "normal" if self.docx else "disabled"
        for b in (self.docx_btn, self.pdf_btn, self.folder_btn):
            b.configure(state=state)
        has_pdf = bool(self.docx and self.docx.with_suffix(".pdf").exists())
        self.pdf_btn.configure(text="Open PDF" if has_pdf or not self.docx else "Create PDF")

    def _summary_text(self) -> str:
        text = re.sub(r"\[\[IMAGE:.*?\]\]", "", tidy(self.result.analysis.summary))
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _render(self) -> None:
        r = self.result
        if r is None:
            return
        parts: list[tuple] = [
            (f"{r.ref.title or r.ref.video_id}\n", "title"),
            (f"{format_ts(r.transcript.duration)}   {', '.join(r.analysis.themes)}\n\n", "muted"),
        ]
        if self.view_tab.get() == "Transcript":
            for s in r.transcript.segments:
                parts += [(format_ts(s.start), "link", s.start), (f"  {s.text}\n", "body")]
            self._write(parts)
            return

        for w in r.warnings:
            parts.append((f"{w}\n\n", "warn"))
        in_code = False
        for line in self._summary_text().splitlines():
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                parts.append((line + "\n", "code"))
                continue
            line = line.strip()
            if not line:
                continue
            heading = re.match(r"#{1,6}\s+(.*)", line)
            bullet = re.match(r"[-*]\s+(.*)", line)
            if heading:
                parts.append(("".join(t for t, _ in inline_pieces(plain(heading[1]))) + "\n", "heading"))
                continue
            base = "bullet" if bullet else "body"
            if bullet:
                parts.append(("•  ", base))
                line = bullet[1]
            for piece, style in inline_pieces(line):
                if style == "math":
                    piece = to_text(piece)
                parts.append((piece, (base, style) if style else base))
            parts.append(("\n", base))
        if r.analysis.key_moments:
            parts.append(("Key moments\n", "heading"))
            for m in r.analysis.key_moments:
                parts += [(format_ts(m.timestamp), "link", m.timestamp),
                          (f"  {plain(m.title)}", ("bullet", "bold")), (f"  {plain(m.reason)}\n", "bullet")]
        self._write(parts)

    def _write(self, parts: list[tuple]) -> None:
        """Fill the viewer with (text, tags[, seconds]) pieces."""
        t = self.view._textbox  # CTkTextbox blocks fonts on tags
        dark = ctk.get_appearance_mode() == "Dark"
        scale = self.view._get_widget_scaling()

        def font(size: int, *style: str):
            return ("Segoe UI", -round(size * scale), *style)

        pick = 1 if dark else 0
        t.tag_configure("title", font=font(21, "bold"), spacing1=4, spacing3=2)
        t.tag_configure("heading", font=font(16, "bold"), spacing1=16, spacing3=6)
        t.tag_configure("body", font=font(14), spacing2=4, spacing3=8)
        t.tag_configure("bullet", font=font(14), lmargin1=round(12 * scale),
                        lmargin2=round(28 * scale), spacing2=4, spacing3=6)
        t.tag_configure("muted", font=font(13), foreground=MUTED[pick])
        t.tag_configure("warn", font=font(13), foreground=DANGER[pick])
        t.tag_configure("bold", font=font(14, "bold"))
        t.tag_configure("italic", font=font(14, "italic"))
        t.tag_configure("math", font=("Cambria", -round(15 * scale)))
        t.tag_configure("code", font=("Consolas", -round(13 * scale)))
        t.tag_configure("link", font=font(13), foreground=ACCENT[pick], lmargin1=round(12 * scale))
        t.tag_bind("link", "<Enter>", lambda _e: t.configure(cursor="hand2"))
        t.tag_bind("link", "<Leave>", lambda _e: t.configure(cursor=""))

        self.view.configure(state="normal")
        self.view.delete("1.0", "end")
        for tag in t.tag_names():
            if tag.startswith("at-"):
                t.tag_delete(tag)
        for text, tags, *seconds in parts:
            tags = (tags,) if isinstance(tags, str) else tags
            if seconds:
                tag = f"at-{int(seconds[0])}"
                t.tag_bind(tag, "<Button-1>", lambda _e, s=int(seconds[0]): self._watch(s))
                tags = (*tags, tag)
            t.insert("end", text, tags)
        self.view.configure(state="disabled")

    def _watch(self, seconds: int) -> None:
        webbrowser.open(
            f"https://www.youtube.com/watch?v={self.result.ref.video_id}&t={seconds}s"
        )

    def _copy(self) -> None:
        text = (self.result.transcript.as_text(with_timestamps=True)
                if self.view_tab.get() == "Transcript" else self._summary_text())
        self.clipboard_clear()
        self.clipboard_append(text)
        self.copy_btn.configure(text="Copied")
        self.after(1500, lambda: self.copy_btn.configure(text="Copy"))

    def _open_file(self, path: Path | None) -> None:
        if path and path.exists():
            _open(path)
        else:
            messagebox.showwarning("File not found", f"This file was moved or deleted:\n{path}")

    def _open_folder(self) -> None:
        self._open_file(self.docx.parent if self.docx else None)

    def _open_pdf(self) -> None:
        docx = self.docx
        pdf = docx.with_suffix(".pdf")
        if pdf.exists():
            _open(pdf)
            return
        self.pdf_btn.configure(state="disabled", text="Creating…")

        def work() -> None:
            from yt_digest.document import export_pdf
            made = export_pdf(docx)

            def done() -> None:
                self._refresh_actions()
                if made:
                    _open(made)
                else:
                    messagebox.showwarning(
                        "No PDF made", "Creating a PDF needs Microsoft Word or LibreOffice.")
            self.q.put(("call", done))
        threading.Thread(target=work, daemon=True).start()

    # ---- library ----

    def _build_library(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(page, text="Library", text_color=TEXT,
                     font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, sticky="w")
        self.lib = ctk.CTkScrollableFrame(page, fg_color="transparent")
        self.lib.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self.lib.grid_columnconfigure(0, weight=1)
        return page

    def _fill_library(self) -> None:
        for child in self.lib.winfo_children():
            child.destroy()
        items = list_digests()
        if not items:
            ctk.CTkLabel(self.lib, text="Digests you make from now on are listed here.",
                         text_color=MUTED).grid(row=0, column=0, sticky="w", pady=8)
        for i, item in enumerate(items):
            ref, transcript = item["result"]["ref"], item["result"]["transcript"]
            row = ctk.CTkFrame(self.lib, fg_color=CARD, corner_radius=10, border_width=1,
                               border_color=LINE)
            row.grid(row=i, column=0, sticky="ew", pady=(0, 8), padx=(0, 8))
            row.grid_columnconfigure(0, weight=1)
            title = ref.get("title") or ref["video_id"]
            ctk.CTkLabel(row, text=title if len(title) < 76 else title[:74] + "…",
                         text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).grid(
                row=0, column=0, sticky="w", padx=16, pady=(10, 0))
            made = time.strftime("%d %b %Y, %H:%M", time.localtime(item["created"]))
            kind = QUICK if item["quick"] else FULL
            ctk.CTkLabel(row, text=f"{made}   {format_ts(transcript['duration'])}   {kind}",
                         text_color=MUTED).grid(row=1, column=0, sticky="w", padx=16, pady=(0, 10))
            _button(row, "Read", lambda it=item: self._open_saved(it), width=80).grid(
                row=0, column=1, rowspan=2, padx=16)

    def _open_saved(self, item: dict) -> None:
        if self._running():
            messagebox.showinfo("Digest running", "Wait for the current digest to finish, or stop it.")
            return
        self.status.grid_remove()
        self._show_result(DigestResult(**item["result"]), Path(item["docx"]))
        self.show_page("New digest")

    # ---- settings ----

    def _build_settings(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(page, text="Settings", text_color=TEXT,
                     font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, sticky="w")
        scroll = ctk.CTkScrollableFrame(page, fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew")
        body = ctk.CTkFrame(scroll, fg_color="transparent")
        body.pack(fill="x", padx=(0, 10))

        card = self.card(body, "API keys",
                         "Add a key for each service you use. You only need one, or none with Ollama.")
        self.keys: dict[str, ctk.CTkEntry] = {}
        for i, (name, page_url) in enumerate(KEY_PAGES.items()):
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.grid_columnconfigure(0, weight=1)
            entry = self.keys[name] = _entry(row, show="•")
            entry.grid(row=0, column=0, sticky="ew")
            entry.bind("<KeyRelease>", lambda _e: self._keys_changed())
            show = _button(row, "Show", None, width=64)
            show.configure(command=lambda e=entry, b=show: self._reveal(e, b))
            show.grid(row=0, column=1, padx=(8, 0))
            _button(row, "Get key", lambda u=page_url: webbrowser.open(u), width=76).grid(
                row=0, column=2, padx=(8, 0))
            self.field(card, i, "OpenAI" if name == "openai-compat" else NAMES[name], row)
        row.grid_configure(pady=(5, 16))

        self.llm = ProviderForm(self, body, "llm", "Summary model",
                                "Reads the transcript and writes the summary.")
        self.vlm = ProviderForm(self, body, "vlm", "Screenshot model",
                                "Picks useful screenshots for full documents. Must accept images.")

        card = self.card(body, "Transcription", "Used when a video has no captions, and for full documents.")
        self.whisper = ctk.CTkOptionMenu(
            card, values=WHISPER_MODELS, height=36, corner_radius=8,
            fg_color=HOVER, button_color=HOVER, button_hover_color=LINE, text_color=TEXT)
        self.field(card, 0, "Speech model", self.whisper)
        self.captions = self._switch(card, "Use YouTube captions for full documents too (faster, less accurate)")
        self.captions.grid(row=1, column=1, sticky="w", pady=(6, 16))

        card = self.card(body, "Output")
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid_columnconfigure(0, weight=1)
        self.out = _entry(row)
        self.out.grid(row=0, column=0, sticky="ew")
        _button(row, "Browse", self._pick_folder, width=80).grid(row=0, column=1, padx=(8, 0))
        self.field(card, 0, "Save to", row)
        self.pdf = self._switch(card, "Also save a PDF (needs Microsoft Word or LibreOffice)")
        self.pdf.grid(row=1, column=1, sticky="w", pady=(6, 16))

        card = self.card(body, "Appearance")
        self.look = ctk.CTkSegmentedButton(
            card, values=["System", "Light", "Dark"], command=self._set_look, height=34,
            corner_radius=8, fg_color=HOVER, unselected_color=HOVER, unselected_hover_color=LINE,
            selected_color=ACCENT, selected_hover_color=ACCENT_HOVER, text_color=TEXT)
        self.field(card, 0, "Theme", self.look)
        self.look.grid_configure(sticky="w", pady=16)
        return page

    def key(self, provider: str) -> str:
        return self.keys[provider].get().strip() if provider in self.keys else ""

    def _keys_changed(self) -> None:
        self.llm._note_model()
        self.vlm._note_model()

    def _reveal(self, entry: ctk.CTkEntry, button: ctk.CTkButton) -> None:
        hidden = entry.cget("show") != ""
        entry.configure(show="" if hidden else "•")
        button.configure(text="Hide" if hidden else "Show")

    def _set_look(self, mode: str) -> None:
        ctk.set_appearance_mode(mode)
        if self.result:
            self._render()
        else:
            self._show_empty()

    def _pick_folder(self) -> None:
        path = filedialog.askdirectory(title="Save digests to")
        if path:
            self.out.delete(0, "end")
            self.out.insert(0, path)

    def _load_values(self) -> None:
        s = self.settings
        keys, forms = dict(s.get("keys", {})), []
        for kind, form in (("llm", self.llm), ("vlm", self.vlm)):
            upper = kind.upper()
            env_provider = getattr(config, f"{upper}_PROVIDER")
            env_url = getattr(config, f"{upper}_{'HOST' if env_provider == 'ollama' else 'BASE_URL'}")
            profiles = {env_provider: {
                "model": getattr(config, f"{upper}_MODEL"),
                "key": getattr(config, f"{upper}_API_KEY") or "",
                "url": env_url or "",
            }}
            provider = s.get(f"{kind}_provider", env_provider)
            if f"{kind}_model" in s:  # settings saved by version 0.1
                profiles[provider] = {
                    "model": s[f"{kind}_model"], "key": s.get(f"{kind}_key", ""), "url": "",
                }
            profiles.update(s.get("profiles", {}).get(kind, {}))
            # Older settings kept a key per role; now each service has one key.
            for name in sorted(profiles, key=lambda n: n != provider):
                old = profiles[name].pop("key", "")
                if old and not keys.get(name):
                    keys[name] = old
            forms.append((form, provider, profiles))
        for name, entry in self.keys.items():
            entry.insert(0, keys.get(name, ""))
        for form, provider, profiles in forms:
            form.load(provider, profiles)
        self.out.insert(0, s.get("output_dir") or str(Path(config.OUTPUT_DIR).resolve()))
        self.whisper.set(s.get("whisper_model", config.WHISPER_MODEL))
        self.look.set(s.get("appearance", "System"))
        for widget, on in (
            (self.screens, not s.get("no_screenshots", False)),
            (self.captions, s.get("prefer_captions", config.PREFER_CAPTIONS)),
            (self.pdf, s.get("export_pdf", config.EXPORT_PDF)),
        ):
            widget.select() if on else widget.deselect()
        self.mode.set(s.get("mode", QUICK))
        self._on_mode(self.mode.get())
        self.screens.configure(command=self._refresh_notice)

    def _current_settings(self) -> dict:
        llm, vlm = self.llm.values(), self.vlm.values()
        return copy.deepcopy({
            "output_dir": self.out.get().strip(),
            "llm_provider": llm["provider"],
            "vlm_provider": vlm["provider"],
            "keys": {name: entry.get().strip() for name, entry in self.keys.items()},
            "profiles": {"llm": self.llm.profiles, "vlm": self.vlm.profiles},
            "whisper_model": self.whisper.get(),
            "no_screenshots": not self.screens.get(),
            "prefer_captions": bool(self.captions.get()),
            "export_pdf": bool(self.pdf.get()),
            "appearance": self.look.get(),
            "mode": self.mode.get(),
        })

    def _save(self) -> None:
        data = self._current_settings()
        if data != self._saved and save_settings(data):
            self._saved = data

    # ---- running ----

    def _running(self) -> bool:
        return bool(self.worker and self.worker.is_alive())

    def _on_return(self, _event) -> None:
        if self.pages["New digest"].winfo_ismapped() and not self._running():
            self._start_or_stop()

    def _start_or_stop(self) -> None:
        if self._running():
            self.cancel.set()
            self.start_btn.configure(state="disabled", text="Stopping…")
            return

        from yt_digest.download import extract_video_id
        url = self.url.get().strip()
        try:
            extract_video_id(url)
        except ValueError:
            self._set_status("That doesn't look like a YouTube video link.", error=True)
            return
        self._refresh_notice()
        if self._needs():
            return
        out = Path(self.out.get().strip() or config.OUTPUT_DIR)
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._set_status(f"Can't use the output folder: {e}", error=True)
            return

        self._save()
        config.OUTPUT_DIR = out
        config.WHISPER_MODEL = self.whisper.get()
        config.EXPORT_PDF = bool(self.pdf.get())
        quick = self.mode.get() == QUICK
        options = {
            "quick": quick,
            "skip_screenshots": not self.screens.get(),
            "captions": bool(self.captions.get()),
        }
        llm = self.llm.values()
        vlm = self.vlm.values() if not quick and self.screens.get() else None

        self.cancel.clear()
        self.started = time.time()
        self.result = self.docx = None
        self._show_empty()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.start_btn.configure(text="Stop", fg_color=DANGER, hover_color=DANGER)
        self._set_status("Starting")
        self.bar.set(0)
        self.bar.grid()
        self.worker = threading.Thread(
            target=self._work, args=(url, llm, vlm, options), daemon=True)
        self.worker.start()

    def _work(self, url: str, llm: dict, vlm: dict | None, options: dict) -> None:
        writer = QueueWriter(self.q)

        def build(kind: str, v: dict):
            return make_provider(kind, v["provider"], v["model"], v["key"], v["url"])

        try:
            with redirect_stdout(writer), redirect_stderr(writer):
                result, path = run(
                    url,
                    progress_callback=lambda s, f: self.q.put(("progress", s, f)),
                    llm_provider=build("llm", llm),
                    vlm_provider=build("vlm", vlm) if vlm else None,
                    cancel_event=self.cancel,
                    on_summary=lambda r: self.q.put(("summary", r.model_copy(deep=True))),
                    **options,
                )
            self.q.put(("done", result, path))
        except DigestCancelled:
            self.q.put(("ended", "Stopped. Finished steps are kept, so starting again is quicker.", False))
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.q.put(("log", traceback.format_exc()))
            self.q.put(("ended", f"Couldn't finish: {str(e)[:300]}", True))

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        self.stage.configure(text=text, text_color=DANGER if error else TEXT)
        if error:
            self.bar.grid_remove()
            self.clock.configure(text="")

    def _finish(self) -> None:
        self.worker = None
        self.start_btn.configure(state="normal", text="Start", fg_color=ACCENT,
                                 hover_color=ACCENT_HOVER)

    def _poll(self) -> None:
        try:
            while True:
                kind, *args = self.q.get_nowait()
                if kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert("end", args[0].replace("\r", "\n"))
                    self.log.see("end")
                    self.log.configure(state="disabled")
                elif kind == "call":
                    args[0]()
                elif kind == "progress":
                    self._set_status(args[0])
                    self.bar.set(args[1])
                elif kind == "summary":
                    self._show_result(args[0], None)
                elif kind == "done":
                    self._finish()
                    result, path = args
                    self._show_result(result, Path(path).resolve())
                    shots = len(result.screenshots)
                    extra = f" with {shots} screenshot{'' if shots == 1 else 's'}" if shots else ""
                    self._set_status(f"Saved {Path(path).name}{extra}")
                    self.bar.grid_remove()
                elif kind == "ended":
                    self._finish()
                    self._set_status(args[0], error=args[1])
                    self.bar.grid_remove()
        except queue.Empty:
            pass
        if self._running():
            m, s = divmod(int(time.time() - self.started), 60)
            self.clock.configure(text=f"{m}:{s:02d}")
        self.after(80, self._poll)

    def _on_close(self) -> None:
        running = self._running()
        if running and not messagebox.askyesno(
            "Digest running", "A digest is still running. Stop it and close?"
        ):
            return
        self.cancel.set()
        self._save()
        self.destroy()
        if running:
            os._exit(0)  # don't linger in the background waiting for a model


def main() -> None:
    # Windowed programs have no console; libraries still expect these to exist.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    _silence_child_consoles()
    if sys.platform == "win32":
        import ctypes
        # Gives the app its own taskbar icon instead of Python's.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("yt-digest.gui")
    try:
        App().mainloop()
    except Exception:
        log = Path.home() / ".yt-digest-crash.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        messagebox.showerror("yt-digest could not start", f"Details were saved to {log}")
        raise


if __name__ == "__main__":
    main()
