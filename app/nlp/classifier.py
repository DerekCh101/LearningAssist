"""Segment classifier: definition | formula | example | irrelevant.

Used by Approach 3 to decide which segments are worth sending to the LLM.

Strategy:
  * Heuristic feature scorer works with zero training data (default).
  * A TF-IDF + LogisticRegression model can be trained from
    `data/label_training.jsonl` when enough labelled examples exist and is
    preferred at inference time.

This is intentionally small and local: it is a *filter*, not a guarantee.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.config import settings

LABELS = ("definition", "formula", "example", "irrelevant")
USEFUL_LABELS = frozenset({"definition", "formula", "example"})

_DEFINITION = re.compile(
    r"(?i)(\b(is|are|refers to|means|is defined as|is called|denotes)\b|"
    r"\bdefinition\b|定义为|是指|指的是|定义)"
)
_FORMULA = re.compile(
    r"([=≈≤≥≠<>∑∏∫∂∇√]|\\(?:sum|prod|int|frac|theta|alpha|beta|lambda|sigma|nabla)\b|"
    r"\b[A-Za-z]\s*\^\s*\d|\b[a-z]\s*_\{?[a-z0-9]+\}?|损失函数|公式|方程)"
)
_EXAMPLE = re.compile(
    r"(?i)(\b(for example|e\.g\.|such as|for instance|example|consider)\b|例如|比如|例子|举例)"
)
_IRRELEVANT = re.compile(
    r"(?i)(^\s*(thank you|questions\?|references|agenda|outline|title slide)\s*$|"
    r"^\s*\d{1,3}\s*$|©|copyright|all rights reserved|保留所有权利)"
)
_KIND_HINT = re.compile(r"(?i)^(definition|formula|equation|example|theorem|lemma|note|summary)")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _features(text: str) -> dict[str, float]:
    words = text.split()
    n = max(len(words), 1)
    cjk = len(_CJK.findall(text))
    # CJK has no spaces: treat every 4 characters as roughly one word unit.
    units = max(len(words), cjk / 4.0, 1.0)
    return {
        "has_definition": float(bool(_DEFINITION.search(text))),
        "has_formula": float(bool(_FORMULA.search(text))),
        "has_example": float(bool(_EXAMPLE.search(text))),
        "irrelevant_marker": float(bool(_IRRELEVANT.search(text))),
        "kind_hint": float(bool(_KIND_HINT.match(text.strip()))),
        "word_ratio": min(units / 40.0, 1.0),
        "too_short": float(units < 4),
        "symbol_ratio": sum(1 for w in words if not w.isalpha()) / n,
    }


def heuristic_label(text: str) -> tuple[str, float]:
    text = text or ""
    f = _features(text)
    if f["irrelevant_marker"] and f["word_ratio"] < 0.2:
        return "irrelevant", 0.8
    if f["has_formula"] and (f["symbol_ratio"] > 0.05 or f["kind_hint"]):
        return "formula", 0.7
    if f["has_example"]:
        return "example", 0.65
    if f["has_definition"] and not f["too_short"]:
        return "definition", 0.65
    if f["too_short"] or f["word_ratio"] < 0.15:
        return "irrelevant", 0.55
    if f["kind_hint"]:
        return "definition", 0.5
    return "irrelevant", 0.5


class SegmentClassifier:
    """Hybrid classifier preferring a trained model, falling back to heuristics."""

    def __init__(self, model_path: Path | str | None = None):
        self.model: Any = None
        self.vectorizer: Any = None
        if model_path is None:
            model_path = settings.data_dir / "classifier.pkl"
        if model_path and Path(model_path).exists():
            try:
                self.load(model_path)
            except Exception:  # noqa: BLE001 - corrupt model should not break the app
                self.model = None
                self.vectorizer = None

    # -- training ---------------------------------------------------------
    @staticmethod
    def read_jsonl(path: Path | str) -> list[tuple[str, str]]:
        examples: list[tuple[str, str]] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text, label = obj.get("text"), obj.get("label")
            if text and label in LABELS:
                examples.append((text, label))
        return examples

    def fit(self, examples: Iterable[tuple[str, str]]) -> SegmentClassifier:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        pairs = list(examples)
        if len(pairs) < 20:
            raise ValueError("Need at least ~20 labelled examples to train the classifier.")
        texts = [t for t, _ in pairs]
        labels = [lbl for _, lbl in pairs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = self.vectorizer.fit_transform(texts)
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.model.fit(X, labels)
        return self

    def save(self, path: Path | str) -> None:
        import pickle

        if self.model is None:
            raise ValueError("Classifier is not trained.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": self.model, "vectorizer": self.vectorizer}, fh)

    def load(self, path: Path | str) -> SegmentClassifier:
        import pickle

        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        self.model = payload["model"]
        self.vectorizer = payload["vectorizer"]
        return self

    # -- inference --------------------------------------------------------
    @property
    def mode(self) -> str:
        return "trained" if self.model is not None else "heuristic"

    def predict(self, text: str) -> tuple[str, float]:
        if self.model is not None and self.vectorizer is not None:
            X = self.vectorizer.transform([text])
            proba = self.model.predict_proba(X)[0]
            idx = int(proba.argmax())
            label = str(self.model.classes_[idx])
            return label, float(proba[idx])
        return heuristic_label(text)

    def is_useful(self, text: str) -> bool:
        label, _ = self.predict(text)
        return label in USEFUL_LABELS

    def label_segments(self, segments) -> list[dict[str, Any]]:
        out = []
        for seg in segments:
            label, score = self.predict(seg.text)
            out.append(
                {
                    "segment": seg,
                    "label": label,
                    "score": score,
                    "useful": label in USEFUL_LABELS,
                }
            )
        return out
