"""On-disk LLM response cache.

Keyed by a SHA-256 hash of (base_url, model, temperature, mode, messages).
Caching makes repeated generation cheap, deterministic for demos, and lets
evaluations run offline once the responses exist.

Toggled with `LA_LLM_CACHE` (default on); stored under `data/llm_cache/`.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from app.config import settings


class ResponseCache:
    def __init__(self, root: Path | str | None = None, enabled: bool | None = None):
        self.root = Path(root) if root else settings.data_dir / "llm_cache"
        self.enabled = settings.llm_cache_enabled if enabled is None else enabled

    @staticmethod
    def make_key(parts: dict[str, Any]) -> str:
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("content")
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, key: str, content: str, meta: dict[str, Any] | None = None) -> None:
        if not self.enabled or not content:
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"content": content, "created_at": time.time(), "meta": meta or {}}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
