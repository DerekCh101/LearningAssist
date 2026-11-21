from app.nlp.mathnorm import (
    clean_span,
    comparable,
    is_junk_answer,
    strip_bullets,
    strip_running_lines,
)
from app.nlp.verify import best_passage_similarity, verify_answer


def test_strip_bullets():
    assert strip_bullets("▶ The linear model maps input to output.") == (
        "The linear model maps input to output."
    )


def test_strip_running_lines():
    text = "Real content here.\nInstructor / COURSE Internal use, do NOT distribute\n8 / 32"
    cleaned = strip_running_lines(text)
    assert "Real content" in cleaned
    assert "Internal use" not in cleaned
    assert "8 / 32" not in cleaned


def test_sum_glyph_repair():
    assert comparable("1 ! i=1") == comparable("1 Σ i=1")
    assert comparable("#M i=1 ω2") == comparable("ΣM i=1 ω2")


def test_unicode_subscripts_fold_to_ascii():
    assert comparable("Σᵢ₌₁ᴺ xᵢ") == comparable("Σ i=1 N x i")


def test_omega_greek_folds():
    assert "omega" in comparable("ω ∈ R^M")
    assert comparable("ω^T x") == comparable("ωT x")


def test_junk_answer_detection():
    assert is_junk_answer("L := 1 ; i=1")
    assert is_junk_answer("...")
    assert not is_junk_answer("A classifier assigns inputs to discrete labels.")


def test_clean_span_removes_bullets_and_footers():
    dirty = "▶ Definition: A classifier maps inputs.\nInstructor / COURSE Internal use, do NOT distribute"
    cleaned = clean_span(dirty)
    assert cleaned.startswith("Definition")
    assert "Internal use" not in cleaned


def test_best_passage_beats_whole_page_for_formula():
    page = (
        "Linear regression intro paragraph.\n"
        "The linear model uses a linear function.\n"
        "min L := 1/N Σ (ωTxi − yi)2\n"
        "Figure: image from a website.\n"
    )
    whole = verify_answer("L = 1/N Σ (ωTxi − yi)²", page, use_embeddings=False)
    passage = best_passage_similarity("L = 1/N Σ (ωTxi − yi)²", page)
    assert passage > 0
    assert passage >= whole.tfidf


def test_hallucination_still_rejected_after_relaxation():
    source = "A classifier is a model that assigns inputs to discrete labels."
    fake = "Quantum entanglement enables faster-than-light chess strategies."
    assert not verify_answer(fake, source, use_embeddings=False).accepted
