import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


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
    return TestClient(main_module.app)


@pytest.fixture()
def sample_pdf(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from make_sample import make_pdf

    return make_pdf(tmp_path / "slides.pdf")


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_upload_and_generate_rulebased(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        resp = client.post(
            "/api/decks",
            files={"file": ("slides.pdf", fh, "application/pdf")},
            data={"approach": "approach1", "cards_per_page": "2"},
        )
    assert resp.status_code == 200, resp.text
    deck = resp.json()["deck"]
    deck_id = deck["id"]
    assert resp.json()["pages"]

    gen = client.post(
        f"/api/decks/{deck_id}/generate",
        json={"approach": "approach1", "cards_per_page": 2},
    )
    assert gen.status_code == 200, gen.text
    cards = gen.json()["cards"]
    assert cards, "expected rule-based cards"
    assert all(c["page_no"] >= 1 for c in cards)

    listing = client.get("/api/decks").json()
    assert any(d["id"] == deck_id for d in listing)

    study = client.get(f"/api/decks/{deck_id}/study").json()
    assert study["cards"]

    card_id = study["cards"][0]["id"]
    reviewed = client.post(f"/api/cards/{card_id}/review", json={"grade": "good"})
    assert reviewed.status_code == 200
    assert reviewed.json()["state"]["repetitions"] == 1


def test_rejects_unsupported_types(client):
    resp = client.post(
        "/api/decks",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


def test_rejects_empty_pdf(client, tmp_path):
    blank = tmp_path / "blank.pdf"
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()
    doc.save(blank)
    doc.close()
    with open(blank, "rb") as fh:
        resp = client.post(
            "/api/decks",
            files={"file": ("blank.pdf", fh, "application/pdf")},
        )
    assert resp.status_code == 422


def test_card_edit_and_delete(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        deck_id = client.post(
            "/api/decks", files={"file": ("slides.pdf", fh, "application/pdf")}
        ).json()["deck"]["id"]
    client.post(f"/api/decks/{deck_id}/generate", json={"approach": "approach1", "cards_per_page": 2})
    cards = client.get(f"/api/decks/{deck_id}").json()["cards"]
    assert cards
    card_id = cards[0]["id"]
    updated = client.patch(f"/api/cards/{card_id}", json={"question": "Edited?"})
    assert updated.json()["question"] == "Edited?"
    assert client.delete(f"/api/cards/{card_id}").json()["deleted"]
    assert client.delete(f"/api/decks/{deck_id}").json()["deleted"]
