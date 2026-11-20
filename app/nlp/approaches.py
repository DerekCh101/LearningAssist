"""Orchestrates the three candidate approaches from project_scope.md §3.

Approach 1: rule-based extraction + generation (no LLM).
Approach 2: extraction + LLM generation, verified/rejected.
Approach 3: extraction + classifier filter + LLM generation + hybrid verification.

All approaches return a common `GeneratedCard` list with page citations and a
status of "accepted" or "unverified", plus an `ApproachReport` summarising what
happened (useful for the §4 comparison and §2 evaluation).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from app.ingestion.extract import SlidePage
from app.ingestion.segment import Segment, segment_page
from app.nlp.classifier import SegmentClassifier
from app.nlp.dedup import deduplicate
from app.nlp.generator import LLMClient, LLMError
from app.nlp.rulebased import generate_from_segments
from app.nlp.verify import verify_answer

APPROACHES = ("approach1", "approach2", "approach3")
APPROACH_LABELS = {
    "approach1": "Approach 1 — Rule-based",
    "approach2": "Approach 2 — LLM + rejection",
    "approach3": "Approach 3 — Classifier + LLM + hybrid verification",
}


@dataclass
class GeneratedCard:
    page_no: int
    question: str
    answer: str
    kind: str
    source_text: str
    status: str = "accepted"
    similarity: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApproachReport:
    approach: str
    pages: int
    segments: int
    useful_segments: int = 0
    llm_calls: int = 0
    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    classifier_mode: str = "n/a"
    embeddings: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approach": self.approach,
            "label": APPROACH_LABELS.get(self.approach, self.approach),
            "pages": self.pages,
            "segments": self.segments,
            "useful_segments": self.useful_segments,
            "llm_calls": self.llm_calls,
            "generated": self.generated,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "classifier_mode": self.classifier_mode,
            "embeddings": self.embeddings,
            "notes": self.notes,
        }


Progress = Callable[[str, int, int], None]


def _collect_segments(pages: list[SlidePage]) -> tuple[list[Segment], dict[int, str]]:
    page_texts = {p.page_no: p.text for p in pages}
    segments: list[Segment] = []
    for page in pages:
        segments.extend(segment_page(page.page_no, page.text))
    return segments, page_texts


def _finalise(
    cards: list[GeneratedCard],
    page_texts: dict[int, str],
    verify: bool,
    report: ApproachReport,
) -> list[GeneratedCard]:
    for card in cards:
        if verify:
            result = verify_answer(card.answer, card.source_text or page_texts.get(card.page_no, ""))
            card.similarity = result.score
            card.status = "accepted" if result.accepted else "unverified"
            card.meta["verification"] = result.to_dict()
            report.embeddings = result.embedding is not None
        else:
            card.status = "accepted"
            card.similarity = 1.0
        if card.status == "accepted":
            report.accepted += 1
        else:
            report.rejected += 1
    report.generated = len(cards)
    return cards


# ---------------------------------------------------------------------------
def run_approach1(
    pages: list[SlidePage],
    cards_per_page: int | None = None,
    progress: Progress | None = None,
) -> tuple[list[GeneratedCard], ApproachReport]:
    cards_per_page = cards_per_page or settings.cards_per_page
    segments, page_texts = _collect_segments(pages)
    report = ApproachReport("approach1", len(pages), len(segments))

    rule_cards = generate_from_segments(segments, max_per_page=cards_per_page)
    page_by_text = {s.text: s.page_no for s in segments}
    cards = [
        GeneratedCard(
            page_no=page_by_text.get(rc.source_text, 1),
            question=rc.question,
            answer=rc.answer,
            kind=rc.kind,
            source_text=rc.source_text,
        )
        for rc in rule_cards
    ]

    # Approach 1 copies spans from the source, so no LLM verification is needed.
    report.notes.append("No LLM used; answers are extracted spans copied from the source.")
    if progress:
        progress("rule-based generation", len(pages), len(pages))
    return _finalise(cards, page_texts, verify=False, report=report), report


# ---------------------------------------------------------------------------
def run_llm_approach(
    pages: list[SlidePage],
    approach: str,
    cards_per_page: int | None = None,
    llm: LLMClient | None = None,
    classifier: SegmentClassifier | None = None,
    progress: Progress | None = None,
) -> tuple[list[GeneratedCard], ApproachReport]:
    cards_per_page = cards_per_page or settings.cards_per_page
    llm = llm or LLMClient()
    segments, page_texts = _collect_segments(pages)
    report = ApproachReport(approach, len(pages), len(segments))

    if not llm.available:
        report.notes.append("No LLM configured — falling back to Approach 1 (rule-based).")
        cards, fallback = run_approach1(pages, cards_per_page, progress)
        report.generated = fallback.generated
        report.accepted = fallback.accepted
        report.rejected = fallback.rejected
        report.notes.extend(fallback.notes)
        return cards, report

    if approach == "approach3":
        classifier = classifier or SegmentClassifier()
        report.classifier_mode = classifier.mode
        labelled = classifier.label_segments(segments)
        useful = [item["segment"] for item in labelled if item["useful"]]
        report.useful_segments = len(useful)
        report.notes.append(
            f"Classifier ({classifier.mode}) kept {len(useful)}/{len(segments)} segments."
        )
    else:
        useful = segments

    by_page: dict[int, list[Segment]] = {}
    for seg in useful:
        by_page.setdefault(seg.page_no, []).append(seg)

    cache_hits_before = llm.cache_hits

    cards: list[GeneratedCard] = []
    page_numbers = sorted(by_page)
    batch_size = max(1, settings.llm_batch_pages)
    batches = [
        page_numbers[i : i + batch_size] for i in range(0, len(page_numbers), batch_size)
    ]
    for i, batch in enumerate(batches, start=1):
        source_texts: dict[int, str] = {}
        for page_no in batch:
            source_texts[page_no] = "\n".join(s.text for s in by_page[page_no])[
                : settings.max_segment_chars * 2
            ]
        try:
            report.llm_calls += 1
            llm_cards = llm.generate_cards_multi(source_texts, max_cards=cards_per_page)
        except LLMError as exc:
            report.notes.append(f"Pages {batch}: LLM error: {exc}")
            continue
        for page_no, lc in llm_cards:
            cards.append(
                GeneratedCard(
                    page_no=page_no,
                    question=lc.question,
                    answer=lc.answer,
                    kind=lc.kind,
                    source_text=source_texts[page_no],
                )
            )
        if progress:
            label = f"page {batch[0]}" if len(batch) == 1 else f"pages {batch[0]}–{batch[-1]}"
            progress(label, i, len(batches))

    report.notes.append("Answers verified against their source page; unsupported cards rejected.")
    hits = llm.cache_hits - cache_hits_before
    if hits:
        report.notes.append(f"{hits} LLM response(s) served from cache.")
    cards, duplicates = deduplicate(cards)
    if duplicates:
        report.notes.append(f"Dropped {len(duplicates)} near-duplicate card(s).")
    return _finalise(cards, page_texts, verify=True, report=report), report


# ---------------------------------------------------------------------------
def run_approach(
    pages: list[SlidePage],
    approach: str = "approach3",
    cards_per_page: int | None = None,
    llm: LLMClient | None = None,
    classifier: SegmentClassifier | None = None,
    progress: Progress | None = None,
) -> tuple[list[GeneratedCard], ApproachReport]:
    if approach not in APPROACHES:
        raise ValueError(f"Unknown approach: {approach}")
    if approach == "approach1":
        return run_approach1(pages, cards_per_page, progress)
    return run_llm_approach(pages, approach, cards_per_page, llm, classifier, progress)
