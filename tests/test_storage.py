import time

from app.storage.db import Database


def _db(tmp_path):
    return Database(tmp_path / "t.sqlite3")


def _deck(db, deck_id="d1"):
    db.create_deck(deck_id, "Deck", "src.pdf", ".pdf", "approach1")


def _card(db, cid, deck_id="d1", status="accepted", page=1):
    db.add_card(
        {
            "id": cid,
            "deck_id": deck_id,
            "page_no": page,
            "question": f"Q {cid}",
            "answer": "A",
            "status": status,
        }
    )


def test_bulk_accept_unverified(tmp_path):
    db = _db(tmp_path)
    _deck(db)
    _card(db, "c1", status="unverified")
    _card(db, "c2", status="unverified")
    _card(db, "c3", status="accepted")
    assert db.bulk_update_status("d1", "unverified", "accepted") == 2
    assert len(db.list_cards("d1", status="unverified")) == 0
    assert len(db.list_cards("d1", status="accepted")) == 3


def test_bulk_delete_unverified(tmp_path):
    db = _db(tmp_path)
    _deck(db)
    _card(db, "c1", status="unverified")
    _card(db, "c2", status="accepted")
    assert db.bulk_delete("d1", "unverified") == 1
    assert len(db.list_cards("d1")) == 1


def test_due_cards_new_limit(tmp_path):
    db = _db(tmp_path)
    _deck(db)
    for i in range(5):
        _card(db, f"new{i}")
    # mark two as previously reviewed (due now)
    for cid in ("new0", "new1"):
        db.upsert_review(
            cid,
            {"ease": 2.5, "interval_days": 1, "repetitions": 2,
             "due_at": time.time() - 10, "last_reviewed": time.time() - 100, "lapses": 0},
        )
    cards = db.due_cards("d1", new_limit=2)
    assert len(cards) == 4  # 2 reviewed + 2 new
    reviewed = [c for c in cards if c["repetitions"] > 0]
    assert len(reviewed) == 2


def test_deck_stats_counts_leeches(tmp_path):
    db = _db(tmp_path)
    _deck(db)
    _card(db, "c1")
    db.upsert_review(
        "c1",
        {"ease": 1.4, "interval_days": 0.1, "repetitions": 0,
         "due_at": time.time(), "last_reviewed": time.time(), "lapses": 5},
    )
    assert db.deck_stats("d1")["leeches"] == 1


def test_list_cards_filter_by_status(tmp_path):
    db = _db(tmp_path)
    _deck(db)
    _card(db, "c1", status="accepted")
    _card(db, "c2", status="unverified")
    assert [c["id"] for c in db.list_cards("d1", "unverified")] == ["c2"]
