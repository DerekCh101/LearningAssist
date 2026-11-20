from app.ingestion.segment import segment_page
from app.nlp.classifier import heuristic_label
from app.nlp.rulebased import generate_from_segments


def test_chinese_definition_generates_card():
    text = "定义：分类器是一种将输入映射到离散标签的模型。"
    cards = generate_from_segments(segment_page(1, text))
    assert cards, "expected a card for a Chinese definition"
    assert "分类器" in cards[0].question
    assert cards[0].kind == "definition"


def test_chinese_definition_classified_useful():
    assert heuristic_label("定义：分类器是一种将输入映射到离散标签的模型。")[0] == "definition"


def test_chinese_example_classified_useful():
    assert heuristic_label("例如：垃圾邮件过滤器把邮件标记为垃圾。")[0] == "example"


def test_short_chinese_filler_is_irrelevant():
    assert heuristic_label("谢谢")[0] == "irrelevant"


def test_english_definition_still_works():
    cards = generate_from_segments(
        segment_page(1, "Definition: A classifier is a model that assigns discrete labels.")
    )
    assert cards and cards[0].kind == "definition"
