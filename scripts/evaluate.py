"""Evaluation harness (project_scope.md §2).

Produces, per approach, on the provided slides:
  * card count and per-page coverage
  * verification precision (share of generated cards that pass grounding checks)
  * a manual spot-check table (card, answer, source snippet, similarity)

Usage:
    uv run python scripts/evaluate.py --source data/samples/ml_intro.pdf
    uv run python scripts/evaluate.py --source slides.pdf --approaches approach1 approach2 approach3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.extract import extract, with_quality  # noqa: E402
from app.ingestion.segment import segment_page  # noqa: E402
from app.nlp.approaches import APPROACHES, run_approach  # noqa: E402
from app.nlp.verify import verify_answer  # noqa: E402


def coverage(cards, page_numbers) -> float:
    if not page_numbers:
        return 0.0
    covered = {c.page_no for c in cards}
    return len(covered & set(page_numbers)) / len(page_numbers)


def evaluate(source: Path, approaches: list[str], cards_per_page: int,
             gold: Path | None = None) -> dict:
    pages = extract(source)
    assessed = with_quality(pages)
    usable = [p for p, q in assessed if q != "empty"]
    segments = {p.page_no: segment_page(p.page_no, p.text) for p in usable}
    results = {}

    for approach in approaches:
        cards, report = run_approach(usable, approach, cards_per_page)
        checked = 0
        supported = 0
        rows = []
        for card in cards:
            result = verify_answer(card.answer, card.source_text, use_embeddings=True)
            checked += 1
            supported += int(result.accepted)
            rows.append(
                {
                    "page": card.page_no,
                    "kind": card.kind,
                    "question": card.question,
                    "answer": card.answer,
                    "similarity": round(result.score, 3),
                    "accepted": result.accepted,
                    "source": card.source_text[:160].replace("\n", " "),
                }
            )
        precision = supported / checked if checked else 0.0
        useful_pages = [p for p in segments if segments[p]]
        results[approach] = {
            "report": report.to_dict(),
            "cards": checked,
            "grounded_precision": round(precision, 3),
            "page_coverage": round(coverage(cards, useful_pages), 3),
            "spot_check": rows,
        }
        if gold:
            results[approach]["gold"] = match_gold(cards, gold)
    return results


def match_gold(cards, gold: list[dict]) -> dict:
    """Measure how many gold items are covered by at least one generated card.

    A card matches a gold item when it is on the same page and its question+answer
    contains every `must_include` phrase (case-insensitive).
    """
    matched = 0
    details = []
    for item in gold:
        phrases = [p.lower() for p in item.get("must_include", [])]
        page = item.get("page")
        hit = None
        for card in cards:
            if page is not None and card.page_no != page:
                continue
            blob = f"{card.question} {card.answer}".lower()
            if all(phrase in blob for phrase in phrases):
                hit = card
                break
        matched += int(hit is not None)
        details.append(
            {
                "gold": item.get("note", str(item)),
                "matched": hit is not None,
                "card": None if hit is None else hit.question,
            }
        )
    recall = matched / len(gold) if gold else 0.0
    return {"gold_recall": round(recall, 3), "items": details}


def to_markdown(results: dict) -> str:
    lines = ["# Evaluation report", ""]
    has_gold = any("gold" in r for r in results.values())
    if has_gold:
        lines.append("| Approach | Cards | Grounded precision | Page coverage | Gold recall |")
        lines.append("|---|---|---|---|---|")
    else:
        lines.append("| Approach | Cards | Grounded precision | Page coverage |")
        lines.append("|---|---|---|---|")
    for name, r in results.items():
        label = r["report"]["label"]
        if has_gold:
            gold = r.get("gold", {}).get("gold_recall", 0.0)
            lines.append(
                f"| {label} | {r['cards']} | {r['grounded_precision']:.0%} | "
                f"{r['page_coverage']:.0%} | {gold:.0%} |"
            )
        else:
            lines.append(f"| {label} | {r['cards']} | {r['grounded_precision']:.0%} | {r['page_coverage']:.0%} |")
    lines.append("")
    for name, r in results.items():
        lines.append(f"## {r['report']['label']}")
        for note in r["report"]["notes"]:
            lines.append(f"- {note}")
        if r.get("gold"):
            lines.append("")
            lines.append("### Gold-set coverage")
            lines.append("| Expected content | Matched | Generated card |")
            lines.append("|---|---|---|")
            for item in r["gold"]["items"]:
                card = (item["card"] or "").replace("|", "\\|")[:70]
                lines.append(
                    f"| {item['gold']} | {'✓' if item['matched'] else '✗'} | {card} |"
                )
        lines.append("")
        lines.append("| Page | Kind | Question | Answer | Support | OK |")
        lines.append("|---|---|---|---|---|---|")
        for row in r["spot_check"]:
            q = row["question"].replace("|", "\\|")[:70]
            a = row["answer"].replace("|", "\\|")[:70]
            lines.append(
                f"| {row['page']} | {row['kind']} | {q} | {a} | {row['similarity']:.2f} | {'✓' if row['accepted'] else '✗'} |"
            )
        lines.append("")
    lines.append("> Manual spot-check: confirm each answer appears on its cited page before relying on it.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate flashcard generation approaches.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--approaches", nargs="*", default=["approach1", "approach2", "approach3"])
    parser.add_argument("--cards-per-page", type=int, default=3)
    parser.add_argument("--gold", type=Path, default=None,
                        help="Optional JSON gold set for recall measurement")
    parser.add_argument("--out", type=Path, default=Path("data/evaluation_report.md"))
    args = parser.parse_args()

    for approach in args.approaches:
        if approach not in APPROACHES:
            parser.error(f"Unknown approach: {approach}")

    gold = None
    if args.gold:
        gold = json.loads(args.gold.read_text(encoding="utf-8"))

    results = evaluate(args.source, args.approaches, args.cards_per_page, gold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(results), encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(to_markdown(results))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
