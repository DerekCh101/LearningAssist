"""Turn a page's text into meaningful text segments for downstream extraction.

A slide usually mixes a title, bullet points, equations and examples. We keep
line structure (so "Definition: X is Y" stays one unit) and group bullets under
their heading, then split oversized blobs on blank lines / sentences.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import settings

_HEADING_HINT = re.compile(
    r"(?i)^(definition|define|formula|equation|example|theorem|lemma|note|key|"
    r"summary|concept|important|observation)\b"
)
_EQUATION_HINT = re.compile(
    r"([=≈≤≥<>]|\\(?:sum|prod|int|frac|theta|alpha|beta|lambda|sigma|nabla)\b|\^|_\{)"
)
_BULLET = re.compile(r"^\s*(?:[-*•·▪◦]|\d+[.)]|[a-zA-Z][.)])\s+")


@dataclass
class Segment:
    page_no: int
    index: int
    text: str

    @property
    def is_equationish(self) -> bool:
        return bool(_EQUATION_HINT.search(self.text))


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    # prefer paragraph boundaries
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if len(block) <= limit:
            chunks.append(block)
            continue
        # split by sentences, then hard-wrap very long sentences
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\u4e00-\u9fff])", block)
        buf = ""
        for sent in sentences:
            if len(buf) + len(sent) + 1 <= limit:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    chunks.append(buf)
                while len(sent) > limit:
                    chunks.append(sent[:limit].strip())
                    sent = sent[limit:].strip()
                buf = sent
        if buf:
            chunks.append(buf)
    return [c for c in chunks if c.strip()]


def segment_page(page_no: int, text: str) -> list[Segment]:
    text = (text or "").strip()
    if not text:
        return []

    lines = [ln.rstrip() for ln in text.split("\n")]
    blocks: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append(current)
                current = []
            continue
        starts_new = bool(_HEADING_HINT.match(stripped)) or bool(_BULLET.match(line))
        if starts_new and current:
            blocks.append(current)
            current = [stripped]
        else:
            current.append(stripped)
    if current:
        blocks.append(current)

    raw_segments: list[str] = []
    for block in blocks:
        joined = "\n".join(block).strip()
        if not joined:
            continue
        if len(joined) > settings.max_segment_chars * 2:
            raw_segments.extend(_split_long(joined, settings.max_segment_chars))
        else:
            raw_segments.append(joined)

    segments: list[Segment] = []
    for raw in raw_segments:
        if len(raw.strip()) < settings.min_segment_chars:
            continue
        segments.append(Segment(page_no=page_no, index=len(segments), text=raw.strip()))
    return segments


def segment_pages(pages) -> list[Segment]:
    out: list[Segment] = []
    for page in pages:
        page_no = page.page_no if hasattr(page, "page_no") else page[0]
        text = page.text if hasattr(page, "text") else page[1]
        out.extend(segment_page(page_no, text))
    return out
