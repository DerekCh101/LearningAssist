import csv
import io


def _make_deck(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        deck_id = client.post(
            "/api/decks", files={"file": ("slides.pdf", fh, "application/pdf")}
        ).json()["deck"]["id"]
    client.post(f"/api/decks/{deck_id}/generate", json={"approach": "approach1", "cards_per_page": 2})
    return deck_id


def test_export_csv(client, sample_pdf):
    deck_id = _make_deck(client, sample_pdf)
    resp = client.get(f"/api/decks/{deck_id}/export.csv")
    assert resp.status_code == 200
    assert "attachment" in resp.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    assert rows and {"question", "answer"} <= set(rows[0])


def test_export_anki(client, sample_pdf):
    deck_id = _make_deck(client, sample_pdf)
    resp = client.get(f"/api/decks/{deck_id}/export.anki.txt")
    assert resp.status_code == 200
    assert "#separator:tab" in resp.text


def test_import_csv_creates_deck(client):
    content = b"question,answer,kind,page\nWhat is X?,A thing.,definition,1\n"
    resp = client.post(
        "/api/decks/import",
        files={"file": ("cards.csv", content, "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["imported"] == 1
    deck_id = body["deck"]["id"]
    cards = client.get(f"/api/decks/{deck_id}").json()["cards"]
    assert cards[0]["question"] == "What is X?"


def test_import_rejects_bad_csv(client):
    resp = client.post(
        "/api/decks/import",
        files={"file": ("cards.csv", b"foo,bar\n1,2\n", "text/csv")},
    )
    assert resp.status_code == 422


def test_regenerate_replaces_by_default(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        deck_id = client.post(
            "/api/decks", files={"file": ("slides.pdf", fh, "application/pdf")}
        ).json()["deck"]["id"]
    first = client.post(f"/api/decks/{deck_id}/generate", json={"approach": "approach1"}).json()
    second = client.post(f"/api/decks/{deck_id}/generate", json={"approach": "approach1"}).json()
    assert second["replaced"] == len(first["cards"])
    assert len(second["cards"]) == len(first["cards"])


def test_regenerate_can_append(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        deck_id = client.post(
            "/api/decks", files={"file": ("slides.pdf", fh, "application/pdf")}
        ).json()["deck"]["id"]
    first = client.post(f"/api/decks/{deck_id}/generate", json={"approach": "approach1"}).json()
    second = client.post(
        f"/api/decks/{deck_id}/generate",
        json={"approach": "approach1", "replace_existing": False},
    ).json()
    assert second["replaced"] == 0
    assert len(second["cards"]) == 2 * len(first["cards"])
