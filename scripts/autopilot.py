"""Autopilot feedback loop: evaluate a deck, propose + apply improvements, re-measure.

This is the "reinforcement" cycle the user asked for, made concrete and measurable:

  1. Run every approach on a PDF.
  2. Score each card with automated checks (grounding, formula hygiene, duplicate
     rate, footer contamination) — a proxy for a human reviewer.
  3. Print a diagnostic report with concrete failure examples.
  4. Re-run after a code change and print the delta.

Usage:
    uv run python scripts/autopilot.py --pdf slides.pdf
    uv run python scripts/autopilot.py --pdf ... --save data/feedback/baseline.json
    uv run python scripts/autopilot.py --pdf ... --compare data/feedback/baseline.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.extract import extract, with_quality  # noqa: E402
from app.nlp.approaches import run_approach  # noqa: E402
from app.nlp.verify import is_meta_question, verify_answer  # noqa: E402

# Patterns that indicate a mangled or metadata-contaminated card.
FOOTER = re.compile(
    r"(COURSE|Internal use|do NOT distribute|Instructor|^\s*\d+\s*/\s*\d+\s*$)", re.MULTILINE
)
MATH_JUNK = re.compile(
    r"\bL\s*:=\s*1\s*;|"
    r"\b[Ll]\s*=\s*1\s*;|"
    r"\b[iIjJ]\s*=\s*1\s*;|"
    r"(?<=\d)\s*!\s*(?=i\s*=)|"
    r"#\s*M\s*;|"
    r"ω\s*→\s*R|"
    r"∥\s*[A-Za-zω]+\s*∥\s*2\s*;\s*2"
)
ANSWER_LEAK = re.compile(r"^(▶|•|\s*[-*]\s)")


def _fragment(answer: str) -> bool:
    """An answer that starts in the middle of a sentence is not a usable card."""
    return bool(re.match(r"\s*[a-z][a-z0-9_]*\s*(?:=|∈|→|≤|≥|;)", answer or ""))


def card_issues(card, page_text: str) -> list[str]:
    issues: list[str] = []
    blob = f"{card.question} {card.answer}"
    if FOOTER.search(blob):
        issues.append("footer")
    if MATH_JUNK.search(card.answer):
        issues.append("mangled_math")
    if _fragment(card.answer):
        issues.append("fragment")
    if ANSWER_LEAK.search(card.answer):
        issues.append("bullet_leak")
    result = verify_answer(card.answer, card.source_text or page_text, use_embeddings=False)
    if not result.accepted and not _short_fact(answer=card.answer, source=card.source_text or page_text):
        # A card that argues with the slide is a different fault from a card
        # whose facts are not on the page; report them separately.
        if is_meta_question(card.answer):
            issues.append("meta_question")
        else:
            issues.append("ungrounded")
    return issues


def _short_fact(answer: str, source: str) -> bool:
    """A short factual answer (a year, a name) whose words all appear in the source."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", answer.lower()) if len(w) > 1]
    if not words or len(words) > 6:
        return False
    src = source.lower()
    return all(w in src for w in words)


def negative_control(pages: list) -> dict[str, float]:
    """Sanity check: invented answers must NOT verify against the slides.

    Guards against "fixing" precision by loosening verification until anything passes.
    A wholly unrelated sentence is the easy case. The harder case, and the one a
    learner would actually be misled by, is a *near-copy* of the page with one
    value changed ("bounded by 7") - that is the one that shorts-circuit the
    verbatim check, so it is tested too.
    """
    fakes: list[str] = []
    for p in pages[:5]:
        text = " ".join((p.text or "").split())
        if not text:
            continue
        head = text[:60]
        # Same wording as the page, with an invented number appended.
        fakes.append(f"{head} by 7.")
        # Same wording, with a claim negated.
        fakes.append(f"{head} is not always true.")
    fakes.append("Quantum entanglement enables faster-than-light chess strategies.")
    scores = [verify_answer(f, p.text, use_embeddings=False) for f in fakes for p in pages[:1]]
    return {
        "false_accepts": sum(1 for r in scores if r.accepted),
        "checked": len(scores),
        "max_score": round(max((r.score for r in scores), default=0.0), 3),
    }


def evaluate_pdf(pdf: Path, approaches: list[str], cards_per_page: int) -> dict[str, Any]:
    pages = extract(pdf)
    assessed = with_quality(pages)
    usable = [p for p, q in assessed if q != "empty"]
    page_text = {p.page_no: p.text for p in usable}
    out: dict[str, Any] = {"pdf": pdf.name, "pages": len(pages), "approaches": {}}
    out["negative_control"] = negative_control(usable)

    for approach in approaches:
        cards, report = run_approach(usable, approach, cards_per_page)
        issues: dict[str, int] = {}
        bad_examples: list[dict[str, Any]] = []
        for card in cards:
            found = card_issues(card, page_text.get(card.page_no, ""))
            for issue in found:
                issues[issue] = issues.get(issue, 0) + 1
            if found and len(bad_examples) < 8:
                bad_examples.append(
                    {
                        "page": card.page_no,
                        "question": card.question[:90],
                        "answer": card.answer[:120],
                        "issues": found,
                    }
                )
        clean = sum(1 for c in cards if not card_issues(c, page_text.get(c.page_no, "")))
        out["approaches"][approach] = {
            "cards": len(cards),
            "clean": clean,
            "clean_rate": round(clean / len(cards), 3) if cards else 0.0,
            "issues": issues,
            "accepted": report.accepted,
            "rejected": report.rejected,
            "notes": report.notes,
            "bad_examples": bad_examples,
        }
    return out


def print_report(result: dict[str, Any], baseline: dict[str, Any] | None) -> None:
    print(f"\n=== {result['pdf']} ({result['pages']} pages) ===")
    nc = result.get("negative_control", {})
    if nc:
        verdict = "PASS" if nc["false_accepts"] == 0 else "FAIL"
        print(
            f"negative control: {verdict} "
            f"({nc['false_accepts']}/{nc['checked']} invented answers accepted, max score {nc['max_score']})"
        )
    for approach, data in result["approaches"].items():
        delta = ""
        if baseline and approach in baseline.get("approaches", {}):
            old = baseline["approaches"][approach]["clean_rate"]
            delta = f"  (was {old:.0%}, {data['clean_rate'] - old:+.0%})"
        print(f"\n{approach}: {data['cards']} cards, clean {data['clean_rate']:.0%}{delta}")
        if data["issues"]:
            print("  issues:", ", ".join(f"{k}={v}" for k, v in sorted(data["issues"].items())))
        for bad in data["bad_examples"][:5]:
            print(f"    p{bad['page']} {bad['issues']} :: {bad['answer'][:80]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate card quality and compare runs.")
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--approaches", nargs="*", default=["approach1", "approach3"])
    parser.add_argument("--cards-per-page", type=int, default=2)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()

    result = evaluate_pdf(args.pdf, args.approaches, args.cards_per_page)
    baseline = None
    if args.compare and args.compare.exists():
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
    print_report(result, baseline)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {args.save}")


if __name__ == "__main__":
    main()
