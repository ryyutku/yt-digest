# src/yt_digest/document.py

"""Write a DigestResult to a .docx file using python-docx.

Screenshots are embedded inline within the walkthrough via [[IMAGE: ts]] markers,
which the LLM inserts into the summary. Every image is capped in both width and
height so it never overflows the page regardless of aspect ratio.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import docx.opc.constants
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

from yt_digest import config
from yt_digest.equations import inline_pieces, plain, tidy, to_omml, to_text
from yt_digest.models import DigestResult, Screenshot, format_ts

# --- regexes -----------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")
_BULLET_RE = re.compile(r"^[-*]\s+(.*)")
# Accept decimal seconds (618.0) OR HH:MM:SS (0:10:18) OR MM:SS (10:18)
_IMAGE_MARKER = re.compile(
    r"\[\[IMAGE:\s*(\d+(?:\.\d+)?|\d+:\d{1,2}(?::\d{1,2})?)\s*\]\]"
)
# Screenshots the summary never mentions; more than this is clutter.
_MAX_EXTRA_VISUALS = 10


def _parse_marker_ts(raw: str) -> float:
    """Parse '618.0' or '0:10:18' or '10:18' into seconds. -1 on failure."""
    raw = raw.strip()
    if ":" not in raw:
        try:
            return float(raw)
        except ValueError:
            return -1.0
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            h, m, s = (int(p) for p in parts)
            return h * 3600 + m * 60 + s
        if len(parts) == 2:
            m, s = (int(p) for p in parts)
            return m * 60 + s
    except ValueError:
        pass
    return -1.0


# --- main entry -------------------------------------------------------------


def write_document(result: DigestResult, pdf: bool | None = None) -> Path:
    """Assemble the .docx and return the path it was saved to.

    `pdf` overrides config.EXPORT_PDF.
    """
    doc = Document()
    _set_base_styles(doc)

    doc.add_heading(result.ref.title or "Video Digest", level=0)

    _add_metadata(doc, result)

    if result.analysis.themes:
        doc.add_heading("Themes", level=1)
        for theme in result.analysis.themes:
            doc.add_paragraph(theme, style="List Bullet")

    doc.add_heading("Summary", level=1)
    _render_markdown(doc, result.analysis.summary, result.screenshots)

    if result.analysis.key_moments:
        doc.add_heading("Key Moments", level=1)
        _add_key_moments(doc, result)

    doc.add_heading("Full Transcript", level=1)
    _add_transcript(doc, result)

    # Read config.OUTPUT_DIR at call time, not import time — the GUI can
    # change it dynamically before each run.
    out_dir = Path(config.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_title = _slugify(result.ref.title or result.ref.video_id)[:50]
    base_name = f"{safe_title}_{result.ref.video_id}"

    output_path = out_dir / f"{base_name}.docx"
    try:
        doc.save(output_path)
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = out_dir / f"{base_name}_{stamp}.docx"
        print(f"[document] primary file locked — saving to {output_path.name}")
        doc.save(output_path)

    if config.EXPORT_PDF if pdf is None else pdf:
        export_pdf(output_path)

    return output_path


# --- helpers -----------------------------------------------------------------


def _set_base_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)


def _add_metadata(doc: Document, result: DigestResult) -> None:
    url = f"https://www.youtube.com/watch?v={result.ref.video_id}"
    para = doc.add_paragraph()
    para.add_run("Source: ").bold = True
    _add_hyperlink(para, url, url)

    info = doc.add_paragraph()
    info.add_run("Duration: ").bold = True
    info.add_run(format_ts(result.transcript.duration))
    info.add_run("    Language: ").bold = True
    info.add_run(result.transcript.language)

    doc.add_paragraph()


def _add_key_moments(doc: Document, result: DigestResult) -> None:
    for moment in result.analysis.key_moments:
        para = doc.add_paragraph(style="List Bullet")
        _add_timestamp_link(para, moment.timestamp, result.ref.video_id)
        para.add_run("  ").bold = True
        para.add_run(plain(moment.title)).bold = True
        _add_styled_runs(para, f" — {moment.reason}")


def _add_transcript(doc: Document, result: DigestResult) -> None:
    for seg in result.transcript.segments:
        text = seg.text.strip()
        if not text:
            continue
        para = doc.add_paragraph()
        _add_timestamp_link(para, seg.start, result.ref.video_id)
        para.add_run("  " + text)


def _add_timestamp_link(para: Paragraph, timestamp: float, video_id: str) -> None:
    if not video_id:
        para.add_run(f"[{format_ts(timestamp)}]").bold = True
        return
    url = f"https://www.youtube.com/watch?v={video_id}&t={int(timestamp)}s"
    _add_hyperlink(para, url, f"[{format_ts(timestamp)}]")


def _add_hyperlink(para: Paragraph, url: str, text: str) -> None:
    part = para.part
    r_id = part.relate_to(
        url,
        docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rPr.append(color)

    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rPr.append(underline)

    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)

    hyperlink.append(run)
    para._p.append(hyperlink)


def _add_styled_runs(para: Paragraph, text: str) -> None:
    pieces = inline_pieces(text)
    # An equation alone on its line is centred, as in a textbook.
    alone = [s for _, s in pieces if s == "math"] == ["math"] and not re.search(
        r"\w", "".join(t for t, s in pieces if s != "math"))
    for piece, style in pieces:
        if style == "math":
            equation = to_omml(piece)
            if equation is None:
                para.add_run(to_text(piece)).italic = True
            else:
                para._p.append(equation)
            continue
        run = para.add_run(piece)
        run.bold = style == "bold" or None  # None keeps the heading style
        run.italic = style == "italic" or None
        if style == "code":
            run.font.name = "Consolas"
    if alone and para.style.name == "Normal":
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _find_nearest_screenshot(
    by_llm_ts: dict[int, Screenshot], target: float, tolerance: float = 15.0
) -> Screenshot | None:
    center = round(target)
    for offset in range(int(tolerance) + 1):
        if offset == 0:
            if center in by_llm_ts:
                return by_llm_ts[center]
            continue
        if center - offset in by_llm_ts:
            return by_llm_ts[center - offset]
        if center + offset in by_llm_ts:
            return by_llm_ts[center + offset]
    return None


def _embed_image(doc: Document, screenshot: Screenshot) -> None:
    from PIL import Image

    if not Path(screenshot.path).exists():
        return

    try:
        with Image.open(screenshot.path) as img:
            w, h = img.size
        aspect = w / h
    except Exception:
        return

    max_w, max_h = 5.8, 4.2
    width = min(max_w, max_h * aspect)

    doc.add_picture(str(screenshot.path), width=Inches(width))
    doc.paragraphs[-1].paragraph_format.keep_with_next = True  # caption stays with it
    cap = doc.add_paragraph()
    cap.add_run(f"▲ {plain(screenshot.caption) or 'Screenshot'}").italic = True
    doc.add_paragraph()


def _render_markdown(
    doc: Document, markdown: str, screenshots: list[Screenshot]
) -> None:
    by_llm_ts: dict[int, Screenshot] = {
        round(s.original_llm_ts): s
        for s in screenshots
        if s.verified and s.original_llm_ts is not None
    }
    placed_ts: set[int] = set()

    in_code = False
    for line in tidy(markdown).splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            para = doc.add_paragraph()
            para.paragraph_format.space_after = Pt(0)
            run = para.add_run(line.rstrip())
            run.font.name, run.font.size = "Consolas", Pt(9.5)
            continue
        if not stripped or re.fullmatch(r"-{3,}|\*{3,}", stripped):
            continue

        marker = _IMAGE_MARKER.search(stripped)
        marker_ts = _parse_marker_ts(marker.group(1)) if marker else None
        if marker_ts is not None and marker_ts < 0:
            marker_ts = None
        text = _IMAGE_MARKER.sub("", stripped).strip() if marker else stripped

        if text:
            heading_match = _HEADING_RE.match(text)
            if heading_match:
                level = min(len(heading_match.group(1)), 3) + 1
                _add_styled_runs(doc.add_heading(level=level), heading_match.group(2))
            else:
                bullet_match = _BULLET_RE.match(text)
                if bullet_match:
                    para = doc.add_paragraph(style="List Bullet")
                    _add_styled_runs(para, bullet_match.group(1))
                else:
                    para = doc.add_paragraph()
                    _add_styled_runs(para, text)

        if marker_ts is not None:
            shot = _find_nearest_screenshot(by_llm_ts, marker_ts)
            if shot:
                _embed_image(doc, shot)
                if shot.original_llm_ts is not None:
                    placed_ts.add(round(shot.original_llm_ts))

    unplaced = [
        s for s in screenshots
        if s.verified
        and (
            s.original_llm_ts is None
            or round(s.original_llm_ts) not in placed_ts
        )
    ]
    if unplaced:
        seen: set[int] = set()
        unique: list[Screenshot] = []
        for s in sorted(unplaced, key=lambda x: x.timestamp):
            key = round(s.timestamp)
            if key in seen:
                continue
            seen.add(key)
            unique.append(s)

        if len(unique) > _MAX_EXTRA_VISUALS:
            step = len(unique) / _MAX_EXTRA_VISUALS
            unique = [unique[int(i * step)] for i in range(_MAX_EXTRA_VISUALS)]
        print(f"[document] {len(unique)} unplaced screenshots → Additional Visuals")
        doc.add_heading("Additional Visuals", level=1)
        for shot in unique:
            para = doc.add_paragraph()
            para.add_run(f"[{format_ts(shot.timestamp)}] ").bold = True
            _embed_image(doc, shot)
    else:
        print(f"[document] all {len(placed_ts)} markers placed inline")


def _slugify(text: str) -> str:
    return re.sub(r"[^\w\-]+", "_", text).strip("_")


# Uses a private Word instance, so documents the user has open are untouched.
# Prints the PID first: if Word hangs, only that process is ended.
_WORD_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | ForEach-Object Id)
$word = New-Object -ComObject Word.Application
Get-Process WINWORD | Where-Object { $before -notcontains $_.Id } |
    Select-Object -First 1 | ForEach-Object { [Console]::Out.WriteLine($_.Id); [Console]::Out.Flush() }
try {
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($env:YTD_DOCX, $false, $true, $false)
    $doc.ExportAsFixedFormat($env:YTD_PDF, 17)
    $doc.Close([ref]0)
} finally {
    $word.Quit([ref]0)
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
"""
_WORD_TIMEOUT = 120


def _pdf_with_word(docx_path: Path, pdf_path: Path) -> None:
    proc = subprocess.Popen(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WORD_SCRIPT],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW,
        env={**os.environ, "YTD_DOCX": str(docx_path), "YTD_PDF": str(pdf_path)},
    )
    try:
        _, err = proc.communicate(timeout=_WORD_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        pid = out.strip().splitlines()[0] if out.strip() else ""
        if pid.isdigit():
            subprocess.run(
                ["taskkill", "/F", "/PID", pid, "/FI", "IMAGENAME eq WINWORD.EXE"],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        raise RuntimeError(f"Word did not finish within {_WORD_TIMEOUT}s") from None
    if proc.returncode:
        raise RuntimeError((err.strip().splitlines() or ["Word failed"])[0])


def export_pdf(docx_path: Path) -> Path | None:
    """Convert with Microsoft Word or LibreOffice. None if neither works."""
    docx_path = Path(docx_path).resolve()
    pdf_path = docx_path.with_suffix(".pdf")
    started = time.time()

    def written() -> bool:
        # An old PDF from an earlier run must not count as success.
        return pdf_path.exists() and pdf_path.stat().st_mtime >= started - 2

    converters = []
    if sys.platform == "win32":
        converters.append(("Word", lambda: _pdf_with_word(docx_path, pdf_path)))
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        converters.append(("LibreOffice", lambda: subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf",
             "--outdir", str(docx_path.parent), str(docx_path)],
            check=True, capture_output=True, timeout=120,
        )))

    for name, convert in converters:
        try:
            convert()
            if written():
                print(f"[document] PDF saved: {pdf_path}")
                return pdf_path
            print(f"[document] {name} wrote no PDF")
        except Exception as e:  # noqa: BLE001 - try the next converter
            print(f"[document] {name} could not make the PDF: {e}")

    print("[document] No PDF made. It needs Microsoft Word or LibreOffice; "
          "set EXPORT_PDF=false to skip it.")
    return None
