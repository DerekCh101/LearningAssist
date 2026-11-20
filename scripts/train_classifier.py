"""Train the segment classifier from data/label_training.jsonl.

    uv run python scripts/train_classifier.py [--data data/label_training.jsonl]

Writes data/classifier.pkl when at least a few dozen labels are present.
The app falls back to heuristics when no model file exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nlp.classifier import SegmentClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the slide-segment classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/label_training.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/classifier.pkl"))
    args = parser.parse_args()

    examples = SegmentClassifier.read_jsonl(args.data)
    print(f"Loaded {len(examples)} labelled examples from {args.data}")
    counts: dict[str, int] = {}
    for _, label in examples:
        counts[label] = counts.get(label, 0) + 1
    print("Label distribution:", counts)

    try:
        classifier = SegmentClassifier().fit(examples)
    except ValueError as exc:
        print(f"Cannot train yet: {exc}")
        print("Add more examples to data/label_training.jsonl (at least ~20).")
        return

    classifier.save(args.out)
    print(f"Saved classifier to {args.out}")


if __name__ == "__main__":
    main()
