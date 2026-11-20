"""Local file storage for uploaded source slides."""
from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

from app.config import settings

ALLOWED_EXTENSIONS = {".pdf", ".pptx", ".ppt"}

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = _SAFE.sub("_", base).strip("._") or "upload"
    return cleaned[:120]


def save_upload(deck_id: str, filename: str, data: bytes) -> Path:
    ext = Path(filename).suffix.lower()
    deck_dir = settings.upload_dir / deck_id
    deck_dir.mkdir(parents=True, exist_ok=True)
    target = deck_dir / f"source{ext}"
    target.write_bytes(data)
    return target


def source_path(deck_id: str, ext: str) -> Path:
    return settings.upload_dir / deck_id / f"source{ext}"


def new_deck_id() -> str:
    return uuid.uuid4().hex[:16]


def new_card_id() -> str:
    return uuid.uuid4().hex[:16]


def remove_deck_files(deck_id: str) -> None:
    deck_dir = settings.upload_dir / deck_id
    if deck_dir.exists():
        shutil.rmtree(deck_dir, ignore_errors=True)
