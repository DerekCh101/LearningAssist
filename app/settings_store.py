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
    # llm_base_url / llm_model / llm_api_key are deliberately absent: they come
    # from the environment only. Loading them from this file let a stored value
    # outlive the code fix, and let any HTTP caller redirect the request that
    # carries the API key. See app/main.py::update_settings.
    "llm_temperature",
    "cards_per_page",
    "tfidf_min_similarity",
    "embed_min_similarity",
    "enable_embeddings",
    "daily_new_card_limit",
)


def purge_llm_credentials(data_dir: Path) -> list[str]:
    """Delete any endpoint/model/key left in settings.json by older versions.

    Returns the names removed. Safe to call on every start-up; a file with
    nothing to remove is left alone.
    """
    path = settings_file(data_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(data, dict):
        return []
    removed = [k for k in ("llm_base_url", "llm_model", "llm_api_key") if k in data]
    if not removed:
        return []
    for key in removed:
        data.pop(key, None)
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):  # pragma: no cover - platform dependent
            os.chmod(tmp, 0o600)
        tmp.replace(path)
    except OSError:  # pragma: no cover - platform dependent
        return []
    return removed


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
