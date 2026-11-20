from app.storage.export import parse_csv, to_anki_tsv, to_csv

CARDS = [
    {"question": "What is a classifier?", "answer": "A model that assigns labels.",
     "kind": "definition", "page_no": 1, "status": "accepted"},
    {"question": "Formula?", "answer": "y = f(x)", "kind": "formula", "page_no": 2,
     "status": "accepted"},
    {"question": "Unverified?", "answer": "Maybe.", "kind": "definition", "page_no": 3,
     "status": "unverified"},
]


def test_csv_export_skips_unverified():
    out = to_csv(CARDS)
    assert "What is a classifier?" in out
    assert "Unverified?" not in out
    assert out.splitlines()[0] == "question,answer,kind,page"


def test_anki_export_has_header_and_tabs():
    out = to_anki_tsv(CARDS, "ML")
    assert "#separator:tab" in out
    assert "#deck:ML" in out
    row = next(line for line in out.splitlines() if "classifier" in line)
    assert "\t" in row
    assert "page 1" in row


def test_csv_roundtrip():
    csv_text = to_csv(CARDS)
    parsed = parse_csv(csv_text)
    assert len(parsed) == 2
    assert parsed[0]["question"] == "What is a classifier?"
    assert parsed[1]["page_no"] == 2


def test_parse_csv_requires_columns():
    try:
        parse_csv("foo,bar\n1,2\n")
    except ValueError as exc:
        assert "question" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_parse_csv_handles_blank_rows_and_bad_page():
    parsed = parse_csv("question,answer,page\nQ1,A1,abc\n,A\nQ2,A2,\n")
    assert len(parsed) == 2
    assert parsed[0]["page_no"] == 1
    assert parsed[1]["page_no"] == 1
