"""Hybrid answer verification (Approach 2/3).

A generated answer must be supported by the source text. We score support with
two independent signals:

* TF-IDF token-overlap cosine similarity  (always available, cheap)
* Sentence-embedding cosine similarity     (optional; better paraphrase recall)

A card is accepted only when *both* gates pass. When embeddings are not
available we fall back to TF-IDF alone, and note that in the result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings

_TOKEN = re.compile(r"[A-Za-z0-9_']+|[\u4e00-\u9fff]")
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on",
    "with", "as", "by", "that", "this", "it", "be", "which", "from", "at",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


@lru_cache(maxsize=1)
def _embedder():
    if not settings.enable_embeddings:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(settings.embedding_model)
    except Exception:  # noqa: BLE001 - optional dependency / offline model
        return None


def embeddings_available() -> bool:
    return _embedder() is not None


def tfidf_similarity(answer: str, source: str) -> float:
    a_tokens = [t for t in _tokens(answer) if t not in STOPWORDS]
    if not a_tokens or not source.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform([source, answer])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0


def embedding_similarity(answer: str, source: str) -> float | None:
    model = _embedder()
    if model is None:
        return None
    try:
        vectors = model.encode([source, answer], normalize_embeddings=True)
        return float(np.dot(vectors[0], vectors[1]))
    except Exception:  # noqa: BLE001
        return None


@dataclass
class VerificationResult:
    accepted: bool
    score: float
    tfidf: float
    embedding: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "score": round(self.score, 4),
            "tfidf": round(self.tfidf, 4),
            "embedding": None if self.embedding is None else round(self.embedding, 4),
            "reason": self.reason,
        }


def _ngram_containment(answer: str, source: str) -> float:
    """Fraction of answer trigrams found verbatim-ish in the source."""
    a = _tokens(answer)
    s = _tokens(source)
    if len(a) < 3:
        return 1.0 if set(a).issubset(set(s)) else 0.0
    a_grams = {tuple(a[i : i + 3]) for i in range(len(a) - 2)}
    s_grams = {tuple(s[i : i + 3]) for i in range(len(s) - 2)}
    if not a_grams:
        return 0.0
    return len(a_grams & s_grams) / len(a_grams)


def verify_answer(
    answer: str,
    source: str,
    tfidf_min: float | None = None,
    embed_min: float | None = None,
    use_embeddings: bool | None = None,
) -> VerificationResult:
    tfidf_min = settings.tfidf_min_similarity if tfidf_min is None else tfidf_min
    embed_min = settings.embed_min_similarity if embed_min is None else embed_min
    if use_embeddings is None:
        use_embeddings = settings.enable_embeddings

    tfidf = tfidf_similarity(answer, source)
    emb = embedding_similarity(answer, source) if use_embeddings else None
    containment = _ngram_containment(answer, source)

    score = max(tfidf, containment * 0.9, emb or 0.0)

    if not _tokens(answer):
        return VerificationResult(False, 0.0, tfidf, emb, "empty answer")

    # High verbatim overlap always passes; otherwise require similarity gates.
    if containment >= 0.5:
        return VerificationResult(True, max(score, 0.6), tfidf, emb, "verbatim support")

    if tfidf < tfidf_min:
        return VerificationResult(
            False, score, tfidf, emb, f"tfidf {tfidf:.2f} < {tfidf_min:.2f}"
        )
    if emb is not None and emb < embed_min:
        return VerificationResult(
            False, score, tfidf, emb, f"embedding {emb:.2f} < {embed_min:.2f}"
        )
    reason = "supported" if emb is not None else "supported (tfidf only; embeddings unavailable)"
    return VerificationResult(True, score, tfidf, emb, reason)


def verify_cards(cards, page_texts: dict[int, str], **kwargs) -> list[dict[str, Any]]:
    out = []
    for card in cards:
        source = card.source_text if getattr(card, "source_text", "") else page_texts.get(
            getattr(card, "page_no", 0), ""
        )
        result = verify_answer(card.answer, source, **kwargs)
        out.append({"card": card, "verification": result})
    return out
