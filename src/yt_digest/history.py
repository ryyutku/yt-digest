# src/yt_digest/history.py

"""Small JSON caches, plus the record of finished digests shown in the GUI."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from yt_digest import config
from yt_digest.models import DigestResult


def cache_file(kind: str, name: str) -> Path:
    return Path(config.CACHE_DIR) / kind / f"{name}.json"


def read_json(path: Path) -> Any | None:
    """Return the parsed file, or None if it is missing or damaged."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: Any) -> None:
    """Write via a temp file so an interrupted run can't leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def save_digest(result: DigestResult, docx_path: Path, quick: bool) -> None:
    name = f"{result.ref.video_id}{'-quick' if quick else ''}"
    write_json(cache_file("digests", name), {
        "created": time.time(),
        "quick": quick,
        "docx": str(Path(docx_path).resolve()),
        "result": result.model_dump(),
    })


def list_digests() -> list[dict]:
    """Finished digests, newest first. Skips ones whose document was deleted."""
    found = []
    for path in (Path(config.CACHE_DIR) / "digests").glob("*.json"):
        data = read_json(path)
        if isinstance(data, dict) and Path(data.get("docx", "")).is_file():
            found.append(data)
    return sorted(found, key=lambda d: d.get("created", 0), reverse=True)
