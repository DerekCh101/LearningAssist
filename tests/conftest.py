"""Shared pytest fixtures."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client(monkeypatch, tmp_path):
    # Point the shared settings object at a temp dir (do NOT reload modules:
    # other modules hold references to the same `settings` instance).
    from app.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "db_path", tmp_path / "test.sqlite3")
    settings.ensure_dirs()

    import app.main as main_module
    import app.storage.db as db_module

    monkeypatch.setattr(main_module, "db", db_module.Database(settings.db_path))
    yield TestClient(main_module.app)


@pytest.fixture()
def sample_pdf(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from make_sample import make_pdf

    return make_pdf(tmp_path / "slides.pdf")


@pytest.fixture()
def sample_pptx(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from make_sample import make_pptx

    return make_pptx(tmp_path / "slides.pptx")
