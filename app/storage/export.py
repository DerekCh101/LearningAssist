"""Deck import/export.

Export formats:
  * CSV  — question, answer, kind, page (UTF-8, spreadsheet friendly)
  * Anki — tab-separated question<tab>answer with `#separator:tab` header

Import: CSV with at least `question` and `answer` columns (page/kind optional).
"""
from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from typing import Any

from app.study.scheduler import initial_state


def _rows(cards: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c for c in cards if c.get("status", "accepted") == "accepted"]


def to_csv(cards: Iterable[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["question", "answer", "kind", "page"])
    for card in _rows(cards):
        writer.writerow(
            [card["question"], card["answer"], card.get("kind", "definition"), card.get("page_no", "")]
        )
    return buf.getvalue()


def to_anki_tsv(cards: Iterable[dict[str, Any]], deck_name: str = "LearningAssist") -> str:
    lines = [
        "#separator:tab",
        "#html:false",
        f"#deck:{deck_name}",
    ]
    for card in _rows(cards):
        question = " ".join(str(card["question"]).split())
        answer = " ".join(str(card["answer"]).split())
        source = f" (page {card['page_no']})" if card.get("page_no") else ""
        lines.append(f"{question}\t{answer}{source}")
    return "\n".join(lines) + "\n"


def parse_csv(content: str) -> list[dict[str, Any]]:
    """Return card dicts; raises ValueError on a missing required column."""
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise ValueError("CSV is empty.")
    fields = {name.strip().lower() for name in reader.fieldnames}
    if not {"question", "answer"} <= fields:
        raise ValueError("CSV must contain 'question' and 'answer' columns.")

    out: list[dict[str, Any]] = []
    for row in reader:
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        question, answer = row.get("question", ""), row.get("answer", "")
        if not question or not answer:
            continue
        page = row.get("page", "")
        try:
            page_no = int(page) if page else 1
        except ValueError:
            page_no = 1
        kind = row.get("kind", "definition") or "definition"
        if kind not in {"definition", "formula", "example"}:
            kind = "definition"
        out.append(
            {
                "question": question,
                "answer": answer,
                "kind": kind,
                "page_no": page_no,
                "status": "accepted",
                "similarity": 1.0,
                "source_text": "",
                "meta": {"imported": True},
            }
        )
    if not out:
        raise ValueError("No valid rows found in CSV.")
    return out


def prepare_for_review(cards: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach initial spaced-repetition state to freshly imported cards."""
    return [{**card, "review": initial_state()} for card in cards]
