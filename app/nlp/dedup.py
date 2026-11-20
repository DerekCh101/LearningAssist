"""Near-duplicate detection for generated cards.

LLMs often emit the same idea twice ("What is ML?" / "Define machine learning").
Keeping duplicates wastes study time, so we drop near-identical questions or
answers while preserving the earliest (lowest page number) card.
"""
from __future__ import annotations

import re
from typing import Iterable, Protocol, TypeVar

_WORD = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")
_STOP = {
    "what", "is", "are", "the", "a", "an", "of", "to", "in", "and", "or", "for",
    "which", "how", "does", "do", "this", "that", "it", "according", "given",
    "define", "definition", "explain", "describe",
}


def normalise(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "") if w.lower() not in _STOP]


def jaccard(a: str, b: str) -> float:
    ta, tb = set(normalise(a)), set(normalise(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class CardLike(Protocol):
    page_no: int
    question: str
    answer: str


T = TypeVar("T", bound=CardLike)


def deduplicate(cards: Iterable[T], threshold: float = 0.75) -> tuple[list[T], list[T]]:
    """Return (kept, dropped). Exact and near-duplicates are dropped."""
    kept: list[T] = []
    dropped: list[T] = []
    for card in sorted(cards, key=lambda c: (c.page_no, len(c.question))):
        duplicate = False
        for seen in kept:
            if jaccard(card.question, seen.question) >= threshold:
                duplicate = True
                break
            if jaccard(card.answer, seen.answer) >= 0.9 and jaccard(
                card.question, seen.question
            ) >= 0.4:
                duplicate = True
                break
        (dropped if duplicate else kept).append(card)
    return kept, dropped
