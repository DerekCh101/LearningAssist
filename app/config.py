"""Application configuration.

All settings can be overridden with environment variables (e.g. via a local
`.env` file, which is git-ignored). Nothing here is committed with a key.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LA_DATA_DIR", BASE_DIR / "data"))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # --- LLM (OpenAI-compatible) -------------------------------------------
    llm_base_url: str = os.environ.get("LA_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    llm_model: str = os.environ.get("LA_LLM_MODEL", "local-model")
    llm_api_key: str = os.environ.get("LA_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")
    llm_temperature: float = float(os.environ.get("LA_LLM_TEMPERATURE", "0.2"))
    llm_timeout: float = float(os.environ.get("LA_LLM_TIMEOUT", "120"))
    # When empty, the app still works with Approach 1 only.

    # --- Named AI backends --------------------------------------------------
    # The browser may switch between these by name, but never supplies a URL or
    # a key: those stay in this file. Letting a visitor post an address would let
    # them point the app at their own server and receive the saved key in the
    # Authorization header.
    llm_backend: str = os.environ.get("LA_LLM_BACKEND", "remote").strip().lower()
    llm_local_base_url: str = os.environ.get(
        "LA_LLM_LOCAL_BASE_URL", "http://127.0.0.1:11434/v1"
    )
    llm_local_model: str = os.environ.get("LA_LLM_LOCAL_MODEL", "qwen2.5:0.5b")
    llm_local_api_key: str = os.environ.get("LA_LLM_LOCAL_API_KEY", "ollama")

    # --- Generation ---------------------------------------------------------
    cards_per_page: int = int(os.environ.get("LA_CARDS_PER_PAGE", "3"))
    max_segment_chars: int = int(os.environ.get("LA_MAX_SEGMENT_CHARS", "1200"))
    min_segment_chars: int = int(os.environ.get("LA_MIN_SEGMENT_CHARS", "12"))
    daily_new_card_limit: int = int(os.environ.get("LA_DAILY_NEW", "40"))

    # Rule-based generation toggles
    classify_slides: bool = _env_bool("LA_CLASSIFY_SLIDES", True)

    # --- Verification -------------------------------------------------------
    tfidf_min_similarity: float = float(os.environ.get("LA_TFIDF_MIN", "0.18"))
    embed_min_similarity: float = float(os.environ.get("LA_EMBED_MIN", "0.45"))
    embedding_model: str = os.environ.get(
        "LA_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    enable_embeddings: bool = _env_bool("LA_ENABLE_EMBEDDINGS", True)

    # --- Ingestion ----------------------------------------------------------
    enable_ocr: bool = _env_bool("LA_ENABLE_OCR", False)
    min_words_per_page: int = int(os.environ.get("LA_MIN_WORDS_PER_PAGE", "3"))

    # --- LLM cache ----------------------------------------------------------
    llm_cache_enabled: bool = _env_bool("LA_LLM_CACHE", True)
    llm_batch_pages: int = int(os.environ.get("LA_LLM_BATCH_PAGES", "1"))

    # --- Runtime paths ------------------------------------------------------
    data_dir: Path = DATA_DIR
    upload_dir: Path = field(default_factory=lambda: DATA_DIR / "uploads")
    db_path: Path = field(default_factory=lambda: DATA_DIR / "learningassist.sqlite3")

    # Accepted upload extensions (in-scope: digital PDF / PPTX)
    max_upload_bytes: int = int(os.environ.get("LA_MAX_UPLOAD_BYTES", str(40 * 1024 * 1024)))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)


BACKENDS = ("remote", "local")


def active_backend(name: str | None = None) -> dict[str, str]:
    """Return the connection details for a named backend.

    Only two names are accepted. Anything else falls back to `remote` rather
    than raising, because a stale value in `.env` should not stop the app from
    starting with the approach that needs no local model.
    """
    chosen = (name or settings.llm_backend or "remote").strip().lower()
    if chosen == "local":
        return {
            "name": "local",
            "base_url": settings.llm_local_base_url,
            "model": settings.llm_local_model,
            "api_key": settings.llm_local_api_key,
        }
    return {
        "name": "remote",
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
        "api_key": settings.llm_api_key,
    }


settings = Settings()
settings.ensure_dirs()
