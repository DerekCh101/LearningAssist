"""Persist user-changed settings to a local JSON file.

Environment variables remain the base defaults. The UI lets a student change
the LLM endpoint/model/key for their own machine; those overrides are written to
`data/settings.json` (git-ignored) and applied on startup.

The API key file is written with owner-only permissions where the OS supports it.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

PERSISTED_KEYS = (
    "llm_base_url",
    "llm_model",
    "llm_api_key",
    "llm_temperature",
    "cards_per_page",
    "tfidf_min_similarity",
    "embed_min_similarity",
    "enable_embeddings",
    "daily_new_card_limit",
)


def settings_file(data_dir: Path) -> Path:
    return data_dir / "settings.json"


def load_overrides(data_dir: Path) -> dict[str, Any]:
    path = settings_file(data_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {k: v for k, v in data.items() if k in PERSISTED_KEYS}


def save_overrides(data_dir: Path, overrides: dict[str, Any]) -> None:
    filtered = {k: v for k, v in overrides.items() if k in PERSISTED_KEYS}
    path = settings_file(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
    with contextlib.suppress(OSError):  # pragma: no cover - platform dependent
        os.chmod(tmp, 0o600)
    tmp.replace(path)


def apply_overrides(settings: Any, overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if hasattr(settings, key) and value is not None:
            setattr(settings, key, value)
