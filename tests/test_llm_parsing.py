import pytest

from app.nlp.generator import _coerce_cards, parse_json_payload


def test_parse_plain_json():
    assert parse_json_payload('{"cards": []}') == {"cards": []}


def test_parse_fenced_json():
    fenced = '```json\n{"cards": [{"question": "Q?", "answer": "A."}]}\n```'
    data = parse_json_payload(fenced)
    assert data["cards"][0]["question"] == "Q?"


def test_parse_json_with_leading_commentary():
    raw = 'Here you go: {"cards": []} — done'
    assert parse_json_payload(raw) == {"cards": []}


def test_parse_invalid_raises():
    with pytest.raises(ValueError):
        parse_json_payload("no json here")


def test_coerce_cards_filters_incomplete_and_normalises_kind():
    cards = _coerce_cards(
        {
            "cards": [
                {"question": "Q1", "answer": "A1", "kind": "formula"},
                {"question": "Q2", "answer": ""},
                {"q": "Q3", "a": "A3", "type": "weird"},
            ]
        }
    )
    assert len(cards) == 2
    assert cards[0].kind == "formula"
    assert cards[1].kind == "definition"
