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


def test_fragment_answers_detected_but_true_short_answers_kept():
    assert is_junk_answer("i=1 is to")
    assert is_junk_answer("i=1 where xi ∈ R^M and")
    assert not is_junk_answer("It mitigates overfitting.")
    assert not is_junk_answer("Each input xi maps to R^M.")


def test_leading_clause_trimming():
    from app.nlp.generator import _clip_leading_clause

    assert _clip_leading_clause("k = 1, with σ(x) := (σ(x, 1)).") == "k = 1"
    assert _clip_leading_clause("with the loss objective function of a model") == (
        "with the loss objective function of a model"
    )
    assert _clip_leading_clause("It maps x to ωT x.") == "It maps x to ωT x."


def test_novel_terms_and_meta_questions_are_caught():
    from app.nlp.verify import is_meta_question, unsupported_terms

    source = "Parametric models assume a finite set of parameters. The complexity of the model is bounded."
    # A name the slide never mentions is a novel claim.
    assert "Sutskever" in unsupported_terms("Ilya Sutskever introduced parametric models.", source)
    # Everyday words are not treated as novel claims, even when the slide
    # phrases the idea differently ("minimize" need not appear on the page).
    assert unsupported_terms("These models have a bounded set of parameters.", source) == []
    assert unsupported_terms("Minimize the average squared error.", source) == []
    # The first word's capital is just a sentence start, not a claim.
    assert unsupported_terms("Complexity is bounded.", source) == []
    assert is_meta_question("The text asks whether k is a parameter.")
    assert not is_meta_question("What is a parametric model?")


def test_wrong_quantity_is_rejected():
    source = "Carl F. Gauss (1801): linear regression."
    assert not verify_answer(
        "Carl F. Gauss introduced linear regression in 1956.", source, use_embeddings=False
    ).accepted
    assert verify_answer(
        "Carl F. Gauss introduced linear regression in 1801.", source, use_embeddings=False
    ).accepted


def test_negated_claim_is_rejected_when_the_slide_says_the_opposite():
    source = (
        "Parametric models assume some finite set of parameters. The complexity of the model "
        "is bounded even if the amount of data is unbounded. Non-Parametric models assume that "
        "the data distribution cannot be defined in terms of such a finite set of parameters."
    )
    # The slide names non-parametric models, so this sentence is supported.
    assert verify_answer(
        "Non-parametric models assume the data distribution cannot be defined.",
        source,
        use_embeddings=False,
    ).accepted
    # A narrow slide with no mention of the negation cannot support it.
    narrow = "Parametric models assume a finite set of parameters. The complexity is bounded."
    assert not verify_answer(
        "Non-parametric models have a bounded number of parameters.",
        narrow,
        use_embeddings=False,
    ).accepted


def test_formula_only_cards_are_judged_by_their_symbols():
    from app.nlp.verify import is_formula_only

    # A pure formula cannot be scored by word overlap.
    assert is_formula_only("k = 1")
    assert verify_answer("k = 1", "batch size k = 1", use_embeddings=False).accepted
    # A number or operator the slide never uses is not grounded.
    assert not verify_answer("k = 7", "batch size k = 1", use_embeddings=False).accepted


def test_meta_question_in_the_question_is_rejected():
    from app.nlp.verify import verify_cards

    class _Card:
        question = "The text asks whether k is a parameter."
        answer = "k is 1"
        page_no = 1
        source_text = "batch size k = 1"

    out = verify_cards([_Card()], {1: "batch size k = 1"}, use_embeddings=False)
    assert not out[0]["verification"].accepted
