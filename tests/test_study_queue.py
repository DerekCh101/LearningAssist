"""Study queue behaviour: the per-session cap, and the explicit way to ignore it."""
from __future__ import annotations


def _make_deck(client, sample_pdf, cards_per_page: int = 3) -> str:
    with open(sample_pdf, "rb") as fh:
        resp = client.post(
            "/api/decks",
            files={"file": ("slides.pdf", fh, "application/pdf")},
            data={"approach": "approach1", "cards_per_page": str(cards_per_page)},
        )
    assert resp.status_code == 200, resp.text
    deck_id = resp.json()["deck"]["id"]
    gen = client.post(
        f"/api/decks/{deck_id}/generate",
        json={"approach": "approach1", "cards_per_page": cards_per_page},
    )
    assert gen.status_code == 200, gen.text
    assert gen.json()["cards"], "expected some cards to test the queue with"
    return deck_id


def test_page_text_is_returned_in_full_for_expansion(client, sample_pdf):
    """The Create page must be able to show a whole page, not a truncated preview."""
    with open(sample_pdf, "rb") as fh:
        resp = client.post(
            "/api/decks",
            files={"file": ("slides.pdf", fh, "application/pdf")},
            data={"approach": "approach1"},
        )
    pages = resp.json()["pages"]
    assert pages
    # `text` carries the whole page; `preview` is only the first 280 characters.
    for p in pages:
        assert p["text"].startswith(p["preview"][:280])
        assert len(p["preview"]) <= 280
        assert len(p["text"]) >= len(p["preview"])

    deck_id = resp.json()["deck"]["id"]
    detail = client.get(f"/api/decks/{deck_id}").json()
    assert all("text" in p for p in detail["pages"])


def test_study_queue_reports_cap(client, sample_pdf, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "daily_new_card_limit", 2)
    deck_id = _make_deck(client, sample_pdf)
    data = client.get(f"/api/decks/{deck_id}/study").json()
    assert data["uncapped"] is False
    assert data["new_limit"] == 2
    assert len(data["cards"]) <= 2


def test_all_cards_ignores_the_cap(client, sample_pdf, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "daily_new_card_limit", 2)
    deck_id = _make_deck(client, sample_pdf)
    capped = client.get(f"/api/decks/{deck_id}/study").json()["cards"]
    full = client.get(f"/api/decks/{deck_id}/study?all_cards=true").json()

    assert full["uncapped"] is True
    assert len(full["cards"]) > len(capped), "the override should expose the suppressed cards"
    assert len({c["id"] for c in full["cards"]}) == len(full["cards"])


def test_all_cards_can_be_reviewed_repeatedly(client, sample_pdf):
    """A whole-deck review must still work after everything has been graded."""
    deck_id = _make_deck(client, sample_pdf)
    first = client.get(f"/api/decks/{deck_id}/study?all_cards=true").json()["cards"]
    for card in first:
        client.post(f"/api/cards/{card['id']}/review", json={"grade": "good"})

    # Every card is now scheduled days away, so the normal queue is (correctly) empty.
    assert client.get(f"/api/decks/{deck_id}/study").json()["cards"] == []

    # Asking for the whole deck again still returns all of them.
    again = client.get(f"/api/decks/{deck_id}/study?all_cards=true").json()["cards"]
    assert len(again) == len(first)


def test_all_cards_ordering_puts_failed_cards_last(client, sample_pdf):
    deck_id = _make_deck(client, sample_pdf)
    cards = client.get(f"/api/decks/{deck_id}/study?all_cards=true").json()["cards"]
    # 'again' schedules the card ten minutes out but leaves repetitions at 0,
    # so ordering must be driven by due_at, not by repetitions.
    client.post(f"/api/cards/{cards[0]['id']}/review", json={"grade": "again"})
    ordered = client.get(f"/api/decks/{deck_id}/study?all_cards=true").json()["cards"]
    assert ordered[-1]["id"] == cards[0]["id"]
    assert ordered[-1]["due_at"] >= max(c["due_at"] for c in ordered[:-1])


def test_zero_new_limit_does_not_hide_everything(sample_pdf, tmp_path):
    """A limit of 0 used to return an empty queue with no explanation."""
    from app.storage.db import Database

    db = Database(tmp_path / "q.sqlite3")
    db.create_deck("d1", "Deck", "f.pdf", "pdf", "approach1", meta={})
    db.add_card(
        {
            "id": "c1",
            "deck_id": "d1",
            "page_no": 1,
            "question": "Q?",
            "answer": "A.",
            "kind": "definition",
            "status": "accepted",
            "source_text": "Q? A.",
        }
    )
    assert len(db.due_cards("d1", new_limit=0)) == 1
