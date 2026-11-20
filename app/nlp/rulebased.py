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
    question = (
        f"What is the formula for {label}?"
        if label and label.lower() not in {"formula", "equation"}
        else "Which formula is shown on this slide?"
    )
    return RuleCard(
        question=question,
        answer=_shorten(" ; ".join(answer_parts)),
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
    """Return 0..2 rule cards for a segment, preferring definition > formula > example."""
    cards: list[RuleCard] = []
    for builder in (_definition_card, _formula_card, _example_card):
        card = builder(segment)
        if card:
            cards.append(card)
            break
    return cards


def generate_from_segments(segments: list[Segment], max_per_page: int = 3) -> list[RuleCard]:
    per_page: dict[int, int] = {}
    out: list[RuleCard] = []
    for seg in segments:
        if per_page.get(seg.page_no, 0) >= max_per_page:
            continue
        for card in generate_from_segment(seg):
            out.append(card)
            per_page[seg.page_no] = per_page.get(seg.page_no, 0) + 1
    return out
