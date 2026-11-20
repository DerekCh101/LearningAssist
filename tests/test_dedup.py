from dataclasses import dataclass

from app.nlp.dedup import deduplicate, jaccard


@dataclass
class Card:
    page_no: int
    question: str
    answer: str


def test_jaccard_ignores_stopwords_and_case():
    a = "What is Machine Learning?"
    b = "Define machine learning"
    assert jaccard(a, b) > 0.5


def test_exact_duplicates_dropped():
    cards = [
        Card(1, "What is a classifier?", "A model that assigns discrete labels."),
        Card(1, "What is a classifier?", "A model that assigns discrete labels."),
    ]
    kept, dropped = deduplicate(cards)
    assert len(kept) == 1
    assert len(dropped) == 1


def test_near_duplicate_questions_dropped():
    cards = [
        Card(1, "What is machine learning?", "A field that learns from data."),
        Card(2, "Define machine learning", "A field that learns from data."),
        Card(2, "What is supervised learning?", "Learning from labelled examples."),
    ]
    kept, dropped = deduplicate(cards)
    assert len(kept) == 2
    assert len(dropped) == 1
    assert {c.page_no for c in kept} == {1, 2}


def test_keeps_earliest_card_on_duplicate():
    cards = [
        Card(3, "What is a perceptron?", "A linear classifier."),
        Card(1, "What is a perceptron?", "A linear classifier."),
    ]
    kept, _ = deduplicate(cards)
    assert kept[0].page_no == 1
