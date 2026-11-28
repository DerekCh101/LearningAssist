"""Regression tests for the invented-value hole in hybrid verification.

A near-copy of a page with one value changed ("bounded by 7") has high verbatim
overlap, so it used to short-circuit the number guard and be accepted - the
opposite of the anti-hallucination guarantee. The guards now run first.
"""
from app.nlp.verify import verify_answer

BOUNDED = "Theorem 3.7. Every convergent sequence is bounded."
GEOMETRIC = "For 0 < b < 1 the sequence (b^n) converges to 0."
P_SERIES = "The series converges if and only if p > 1."


def _accepts(answer: str, source: str) -> bool:
    # A guard must be the *reason* for rejection. Checking only the boolean
    # would pass on the old code too: that rejection fell through to the tfidf
    # gate by accident, so the card was still unsafe if any threshold moved.
    result = verify_answer(answer, source, use_embeddings=False)
    if result.accepted:
        return True
    assert result.reason == "answer contains a number or name that is not on the page", result.reason
    return False


def test_verbatim_answer_is_accepted():
    assert _accepts("Every convergent sequence is bounded.", BOUNDED)


def test_invented_number_on_a_near_copy_is_rejected():
    # The original bug: 0.6 n-gram containment passed the card before the
    # quantity guard ever ran.
    assert not _accepts("Every convergent sequence is bounded by 7.", BOUNDED)


def test_swapped_limit_is_rejected_even_though_the_number_is_on_the_page():
    # "1" appears on the page (in "b < 1"), so a plain subset check passes; the
    # label/value pairing is what catches the contradiction.
    assert not _accepts("The sequence (b^n) converges to 1.", GEOMETRIC)


def test_correct_limit_is_still_accepted():
    assert _accepts("For 0 < b < 1, the sequence (b^n) converges to 0.", GEOMETRIC)


def test_invented_bound_is_rejected():
    assert not _accepts("The series converges if and only if p > 3.", P_SERIES)


def test_correct_bound_is_still_accepted():
    assert _accepts("The series converges if and only if p > 1.", P_SERIES)


def test_card_that_omits_values_the_page_states_is_not_punished():
    # Real cards often state only the conclusion. Omitting "0 < b < 1" must not
    # count as inventing anything.
    assert _accepts("The sequence (b^n) converges to 0.", GEOMETRIC)


def test_invented_number_from_another_model_is_rejected():
    # GPT-3's cost is not on this page (it lists GPT-1 and GPT-2).
    page = "GPT-1: 117 million parameters. Training cost: 1 month on 8 GPUs."
    assert not _accepts("GPT-3's training cost was 3.1 × 10^23 FLOPs.", page)
