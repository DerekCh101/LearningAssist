from pathlib import Path

import pytest

from app.ingestion.extract import extract, with_quality
from app.ingestion.segment import segment_page
from app.nlp.classifier import SegmentClassifier, heuristic_label
from app.nlp.rulebased import generate_from_segments
from app.nlp.verify import verify_answer

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture(scope="session")
def samples():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from make_sample import make_pdf, make_pptx

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "pdf": make_pdf(SAMPLE_DIR / "ml_intro.pdf"),
        "pptx": make_pptx(SAMPLE_DIR / "ml_intro.pptx"),
    }


def test_pdf_extraction_pages(samples):
    pages = extract(samples["pdf"])
    assert len(pages) == 3
    assert "machine learning" in pages[0].text.lower()
    qualities = dict((p.page_no, q) for p, q in with_quality(pages))
    assert qualities[1] == "good"


def test_pptx_extraction_pages(samples):
    pages = extract(samples["pptx"])
    assert len(pages) == 3
    assert "supervised learning" in pages[1].text.lower()


def test_segmentation_splits_definitions():
    text = (
        "Definition: A classifier is a model that assigns inputs to discrete labels.\n"
        "Example: Spam filtering labels email as spam or not spam."
    )
    segs = segment_page(2, text)
    assert len(segs) == 2
    assert segs[0].page_no == 2


def test_rule_generation_has_citations(samples):
    pages = extract(samples["pdf"])
    segs = [s for p in pages for s in segment_page(p.page_no, p.text)]
    cards = generate_from_segments(segs)
    assert cards, "expected at least one rule-based card"
    by_text = {s.text: s.page_no for s in segs}
    assert all(by_text[c.source_text] in {1, 2} for c in cards)
    questions = " ".join(c.question for c in cards)
    assert "machine learning" in questions.lower()


def test_heuristic_classifier_labels():
    assert heuristic_label("Definition: A classifier is a model.")[0] == "definition"
    assert heuristic_label("Example: Using spam filters.")[0] == "example"
    assert heuristic_label("Thank you")[0] == "irrelevant"
    clf = SegmentClassifier(model_path="/nonexistent/classifier.pkl")
    assert clf.mode == "heuristic"


def test_verification_accepts_supported():
    source = "A classifier is a model that assigns inputs to discrete labels."
    result = verify_answer("assigns inputs to discrete labels", source, use_embeddings=False)
    assert result.accepted


def test_verification_rejects_unsupported():
    source = "A classifier is a model that assigns inputs to discrete labels."
    result = verify_answer("neural networks use convolutional layers for images", source,
                           use_embeddings=False)
    assert not result.accepted
