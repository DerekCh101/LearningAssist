"""SQLite storage for decks, pages, cards and study history.

Everything stays on the student's machine. There is no account or remote sync.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS decks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_ext TEXT NOT NULL,
    approach TEXT NOT NULL DEFAULT 'approach3',
    created_at REAL NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pages (
    deck_id TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    text TEXT NOT NULL,
    quality TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (deck_id, page_no),
    FOREIGN KEY (deck_id) REFERENCES decks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cards (
    id TEXT PRIMARY KEY,
    deck_id TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'definition',
    status TEXT NOT NULL DEFAULT 'accepted',   -- accepted | unverified
    source_text TEXT NOT NULL DEFAULT '',
    similarity REAL NOT NULL DEFAULT 0,
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    FOREIGN KEY (deck_id) REFERENCES decks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reviews (
    card_id TEXT PRIMARY KEY,
    ease REAL NOT NULL DEFAULT 2.5,
    interval_days REAL NOT NULL DEFAULT 0,
    repetitions INTEGER NOT NULL DEFAULT 0,
    due_at REAL NOT NULL DEFAULT 0,
    last_reviewed REAL NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (card_id) REFERENCES cards(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reviews_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL,
    grade TEXT NOT NULL,
    reviewed_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cards_deck ON cards(deck_id);
CREATE INDEX IF NOT EXISTS idx_pages_deck ON pages(deck_id);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- decks ------------------------------------------------------------
    def create_deck(
        self,
        deck_id: str,
        name: str,
        source_name: str,
        source_ext: str,
        approach: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO decks (id, name, source_name, source_ext, approach, created_at, meta_json)"
                " VALUES (?,?,?,?,?,?,?)",
                (deck_id, name, source_name, source_ext, approach, time.time(),
                 json.dumps(meta or {})),
            )

    def list_decks(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT d.*,
                          (SELECT COUNT(*) FROM cards c WHERE c.deck_id=d.id AND c.status='accepted') AS card_count,
                          (SELECT COUNT(*) FROM cards c WHERE c.deck_id=d.id AND c.status='unverified') AS unverified_count,
                          (SELECT COUNT(*) FROM pages p WHERE p.deck_id=d.id) AS page_count
                   FROM decks d ORDER BY d.created_at DESC"""
            ).fetchall()
        return [self._deck_row(dict(r)) for r in rows]

    def get_deck(self, deck_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM decks WHERE id=?", (deck_id,)).fetchone()
        return self._deck_row(dict(row)) if row else None

    def rename_deck(self, deck_id: str, name: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("UPDATE decks SET name=? WHERE id=?", (name, deck_id))
            return cur.rowcount > 0

    def delete_deck(self, deck_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM decks WHERE id=?", (deck_id,))
            return cur.rowcount > 0

    @staticmethod
    def _deck_row(row: dict[str, Any]) -> dict[str, Any]:
        meta = row.pop("meta_json", "{}")
        try:
            row["meta"] = json.loads(meta)
        except json.JSONDecodeError:
            row["meta"] = {}
        return row

    # --- pages ------------------------------------------------------------
    def add_page(self, deck_id: str, page_no: int, text: str, quality: str,
                 meta: dict[str, Any] | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pages (deck_id, page_no, text, quality, meta_json)"
                " VALUES (?,?,?,?,?)",
                (deck_id, page_no, text, quality, json.dumps(meta or {})),
            )

    def list_pages(self, deck_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pages WHERE deck_id=? ORDER BY page_no", (deck_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d.pop("meta_json", "{}"))
            except json.JSONDecodeError:
                d["meta"] = {}
            out.append(d)
        return out

    # --- cards ------------------------------------------------------------
    def add_card(self, card: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO cards (id, deck_id, page_no, question, answer, kind, status,
                                      source_text, similarity, meta_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    card["id"], card["deck_id"], card["page_no"], card["question"],
                    card["answer"], card.get("kind", "definition"),
                    card.get("status", "accepted"), card.get("source_text", ""),
                    float(card.get("similarity", 0.0)),
                    json.dumps(card.get("meta", {})), time.time(),
                ),
            )

    def list_cards(self, deck_id: str, status: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM cards WHERE deck_id=?"
        params: list[Any] = [deck_id]
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY page_no, created_at"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._card_row(dict(r)) for r in rows]

    def get_card(self, card_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
        return self._card_row(dict(row)) if row else None

    def update_card(self, card_id: str, **fields: Any) -> bool:
        allowed = {"question", "answer", "kind", "status", "similarity"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "meta" in fields:
            updates["meta_json"] = json.dumps(fields["meta"])
        if not updates:
            return False
        sets = ", ".join(f"{k}=?" for k in updates)
        with self.connect() as conn:
            cur = conn.execute(
                f"UPDATE cards SET {sets} WHERE id=?", (*updates.values(), card_id)
            )
            return cur.rowcount > 0

    def delete_card(self, card_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM cards WHERE id=?", (card_id,))
            return cur.rowcount > 0

    @staticmethod
    def _card_row(row: dict[str, Any]) -> dict[str, Any]:
        try:
            row["meta"] = json.loads(row.pop("meta_json", "{}"))
        except json.JSONDecodeError:
            row["meta"] = {}
        return row

    # --- reviews ----------------------------------------------------------
    def get_review(self, card_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM reviews WHERE card_id=?", (card_id,)).fetchone()
        return dict(row) if row else None

    def upsert_review(self, card_id: str, state: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO reviews (card_id, ease, interval_days, repetitions, due_at,
                                        last_reviewed, lapses)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(card_id) DO UPDATE SET
                     ease=excluded.ease, interval_days=excluded.interval_days,
                     repetitions=excluded.repetitions, due_at=excluded.due_at,
                     last_reviewed=excluded.last_reviewed, lapses=excluded.lapses""",
                (
                    card_id, state["ease"], state["interval_days"], state["repetitions"],
                    state["due_at"], state["last_reviewed"], state.get("lapses", 0),
                ),
            )

    def log_review(self, card_id: str, grade: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO reviews_log (card_id, grade, reviewed_at) VALUES (?,?,?)",
                (card_id, grade, time.time()),
            )

    def due_cards(self, deck_id: str, now: float | None = None,
                  new_limit: int | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.*, COALESCE(r.due_at, 0) AS due_at,
                          COALESCE(r.repetitions, 0) AS repetitions,
                          COALESCE(r.lapses, 0) AS lapses
                   FROM cards c LEFT JOIN reviews r ON r.card_id = c.id
                   WHERE c.deck_id=? AND c.status='accepted' AND COALESCE(r.due_at, 0) <= ?
                   ORDER BY due_at, c.page_no""",
                (deck_id, now),
            ).fetchall()
            cards = [self._card_row(dict(r)) for r in rows]

            # New cards (never reviewed) are capped per session; reviewed ones pass.
            # A limit of 0 used to return an empty queue with no explanation, so
            # treat it as "no cap" rather than silently showing nothing.
            if new_limit is not None and new_limit > 0:
                new_cards = [c for c in cards if c["repetitions"] == 0]
                seen = [c for c in cards if c["repetitions"] > 0]
                cards = seen + new_cards[:new_limit]
                cards.sort(key=lambda c: (c["due_at"], c["page_no"]))
            return cards

    def all_study_cards(self, deck_id: str, now: float | None = None) -> list[dict[str, Any]]:
        """Every accepted card in a deck, whether due or not.

        Used when the learner asks to review a deck again without the per-session
        cap on new cards. Ordered so that cards which are overdue come first,
        then unseen cards, then cards scheduled for the future.
        """
        now = time.time() if now is None else now
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.*, COALESCE(r.due_at, 0) AS due_at,
                          COALESCE(r.repetitions, 0) AS repetitions,
                          COALESCE(r.lapses, 0) AS lapses
                   FROM cards c LEFT JOIN reviews r ON r.card_id = c.id
                   WHERE c.deck_id=? AND c.status='accepted'
                   ORDER BY
                     CASE WHEN COALESCE(r.repetitions, 0) = 0 THEN 1
                          WHEN COALESCE(r.due_at, 0) <= ? THEN 0
                          ELSE 2 END,
                     COALESCE(r.due_at, 0), c.page_no""",
                (deck_id, now),
            ).fetchall()
            return [self._card_row(dict(r)) for r in rows]

    def bulk_update_status(self, deck_id: str, from_status: str, to_status: str) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE cards SET status=? WHERE deck_id=? AND status=?",
                (to_status, deck_id, from_status),
            )
            return cur.rowcount

    def bulk_delete(self, deck_id: str, status: str) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM cards WHERE deck_id=? AND status=?", (deck_id, status)
            )
            return cur.rowcount

    def delete_all_cards(self, deck_id: str) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM cards WHERE deck_id=?", (deck_id,))
            return cur.rowcount

    def page_card_counts(self, deck_id: str) -> dict[int, int]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT page_no, COUNT(*) AS n FROM cards
                   WHERE deck_id=? AND status='accepted' GROUP BY page_no""",
                (deck_id,),
            ).fetchall()
        return {int(r["page_no"]): int(r["n"]) for r in rows}

    def deck_stats(self, deck_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM cards WHERE deck_id=? AND status='accepted'", (deck_id,)
            ).fetchone()[0]
            reviewed = conn.execute(
                """SELECT COUNT(*) FROM reviews r JOIN cards c ON c.id=r.card_id
                   WHERE c.deck_id=? AND c.status='accepted'""",
                (deck_id,),
            ).fetchone()[0]
            due = conn.execute(
                """SELECT COUNT(*) FROM cards c LEFT JOIN reviews r ON r.card_id=c.id
                   WHERE c.deck_id=? AND c.status='accepted' AND COALESCE(r.due_at,0) <= ?""",
                (deck_id, time.time()),
            ).fetchone()[0]
            leeches = conn.execute(
                """SELECT COUNT(*) FROM reviews r JOIN cards c ON c.id=r.card_id
                   WHERE c.deck_id=? AND r.lapses >= 4""",
                (deck_id,),
            ).fetchone()[0]
        return {"cards": total, "reviewed": reviewed, "due": due, "leeches": leeches}
