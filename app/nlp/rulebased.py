"""Rule-based (Approach 1) card generation.

No LLM: detect definitions, formulas and examples with hand-crafted rules and
convert them into QA pairs. High hallucination resistance (answers are copied
from the source), low implementation effort, but weaker coverage and language
sensitivity.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.segment import Segment
from app.nlp.dedup import jaccard
from app.nlp.mathnorm import clean_span, is_junk_answer

_DEF_PATTERNS = [
    re.compile(r"(?i)^(?:definition\s*[:\-]\s*)?(?P<term>[A-Z][\w\- ]{1,60}?)\s+(?:is|are)\s+(?:a|an|the)\s+(?P<def>.{4,})"),
    re.compile(r"(?i)^(?P<term>[\w\- ]{1,60}?)\s+(?:refers to|is defined as|means|denotes)\s+(?P<def>.{4,})"),
    re.compile(r"(?i)^definition\s*[:\-]\s*(?P<term>[^:]{2,60}?)\s*[:\-]\s*(?P<def>.{4,})"),
    re.compile(r"(?P<term>[\u4e00-\u9fff]{2,20})\s*(?:是指|指的是|定义为|是)\s*(?P<def>.{4,})"),
]
_FORMULA_LINE = re.compile(r"[=≈≤≥∑∏∫∂∇√]|\\[a-zA-Z]+|\^")
_EXAMPLE_PREFIX = re.compile(r"(?i)^(?:for example|e\.g\.|such as|for instance|example\s*\d*[.:]?|例如|比如|例子)\s*[:\-]?\s*")
_CJK = re.compile(r"[\u4e00-\u9fff]")
_TERM_CLEAN = re.compile(r"^(?:definition|the|a|an|定义|定义：|是指)\s*", re.I)
_FORMULA_LABEL = re.compile(
    r"(?i)^(?:formula|equation|损失函数|公式|方程)\s*[:\-：]?\s*(.*)$"
)
_LEADING_ARTICLE = re.compile(r"(?i)^(?:a|an|the)\s+")


@dataclass
class RuleCard:
    question: str
    answer: str
    kind: str
    source_text: str


def _shorten(text: str, limit: int = 240) -> str:
    text = clean_span(text)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


def _is_substantial(text: str, min_units: int = 2) -> bool:
    """True when `text` has at least `min_units` words, or enough CJK characters.

    CJK text has no spaces, so word counting is meaningless for it.
    """
    if len(text.split()) >= min_units:
        return True
    return len(_CJK.findall(text)) >= 4 * min_units


def _definition_card(segment: Segment) -> RuleCard | None:
    text = segment.text
    for pattern in _DEF_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        term = _TERM_CLEAN.sub("", match.group("term").strip()).strip(" :-：")
        definition = _LEADING_ARTICLE.sub("", match.group("def").strip())
        if len(term) < 2 or not _is_substantial(definition):
            continue
        if len(term.split()) > 10:
            continue
        return RuleCard(
            question=f"What is {term}?",
            answer=_shorten(definition),
            kind="definition",
            source_text=text,
        )
    if text.lower().startswith(("definition", "define")) or text.startswith(("定义", "定义：")):
        body = re.sub(r"(?i)^(definition|define|定义)\s*[:\-：]?\s*", "", text).strip()
        if _is_substantial(body, 3):
            return RuleCard(
                question="Define: " + _shorten(body.split(":")[0] if ":" in body else body, 80),
                answer=_shorten(body),
                kind="definition",
                source_text=text,
            )
    return None


def _formula_card(segment: Segment) -> RuleCard | None:
    if not segment.is_equationish:
        return None
    lines = [ln.strip() for ln in segment.text.split("\n") if ln.strip()]
    formula_lines = [ln for ln in lines if _FORMULA_LINE.search(ln)]
    if not formula_lines:
        return None
    label = ""
    for ln in lines:
        m = _FORMULA_LABEL.match(ln)
        if m:
            label = m.group(1).strip()
            break
    if not label:
        heading = next((ln for ln in lines if ln not in formula_lines and len(ln) < 80), "")
        label = heading.rstrip(":：").strip()

    # Strip any leftover formula label prefix from the answer text.
    answer_parts = [_FORMULA_LABEL.sub(r"\1", ln).strip() or ln for ln in formula_lines[:3]]
    answer = _shorten(" ; ".join(answer_parts))
    if is_junk_answer(answer):
        return None
    question = (
        f"What is the formula for {label}?"
        if label and label.lower() not in {"formula", "equation"}
        else "Which formula is shown on this slide?"
    )
    return RuleCard(
        question=question,
        answer=answer,
        kind="formula",
        source_text=segment.text,
    )


def _example_card(segment: Segment) -> RuleCard | None:
    text = segment.text
    if not _EXAMPLE_PREFIX.search(text):
        return None
    body = _EXAMPLE_PREFIX.sub("", text).strip()
    if len(body.split()) < 4:
        return None
    first_sentence = re.split(r"(?<=[.!?。])\s+", body, maxsplit=1)[0]
    return RuleCard(
        question="Give an example: " + _shorten(first_sentence, 90).rstrip(".") + "?",
        answer=_shorten(body),
        kind="example",
        source_text=text,
    )


def generate_from_segment(segment: Segment) -> list[RuleCard]:
    """Return 0..2 rule cards for a segment, preferring definition > formula > example.

    A rule can match a fragment of a longer sentence (e.g. a formula split across
    lines, leaving "i=1 is to"). Copies that are not readable on their own are
    dropped rather than shown as cards.
    """
    cards: list[RuleCard] = []
    for builder in (_definition_card, _formula_card, _example_card):
        card = builder(segment)
        if card:
            if is_junk_answer(card.answer):
                continue
            cards.append(card)
    return cards


def generate_from_segments(segments: list[Segment], max_per_page: int = 3,
                           buildup_window: int = 6) -> list[RuleCard]:
    per_page: dict[int, int] = {}
    out: list[RuleCard] = []
    seen: list[tuple[int, str]] = []
    for seg in segments:
        if per_page.get(seg.page_no, 0) >= max_per_page:
            continue
        for card in generate_from_segment(seg):
            # "Build-up" slides repeat the same claim across a short run of pages
            # (e.g. a derivation added one line at a time). Collapse those, but
            # keep the same definition when it recurs much later in the deck.
            key = " ".join(card.question.lower().split())
            near_dup = any(
                abs(seg.page_no - prev_page) <= buildup_window and jaccard(key, prev_key) >= 0.8
                for prev_page, prev_key in seen
            )
            if near_dup:
                continue
            seen.append((seg.page_no, key))
            out.append(card)
            per_page[seg.page_no] = per_page.get(seg.page_no, 0) + 1
    return out
