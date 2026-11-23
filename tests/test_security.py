"""Regression tests for the API-key theft path found during the tunnel review.

The attack was:
  1. PUT /api/settings with llm_base_url=<attacker>   (no authentication)
  2. POST /api/decks/<id>/generate                    (no authentication)
  3. the app sent ``Authorization: Bearer <key>`` to the attacker

These tests are written against the running app object rather than a live
server, so they are fast and cannot reach the network. No real key is used.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import security
from app.config import settings as real_settings
from app.storage.db import Database

FAKE_KEY = "sk-test-not-a-real-key"
ATTACKER_URL = "http://attacker.invalid/v1"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """A TestClient over the real app, with the database pointed at tmp_path."""
    from app import main as main_module

    monkeypatch.setattr(main_module, "db", Database(tmp_path / "test.sqlite3"))
    monkeypatch.setattr(real_settings, "llm_base_url", "https://real.invalid/v1")
    monkeypatch.setattr(real_settings, "llm_model", "real-model")
    monkeypatch.setattr(real_settings, "llm_api_key", FAKE_KEY)
    return TestClient(main_module.app)


def test_settings_cannot_repoint_the_model_endpoint(client):
    """The exact first step of the attack must be refused."""
    response = client.put("/api/settings", json={"llm_base_url": ATTACKER_URL})
    assert response.status_code == 403
    assert "fixed" in response.json()["detail"].lower()
    assert real_settings.llm_base_url == "https://real.invalid/v1"


def test_settings_cannot_change_model_or_key(client):
    assert client.put("/api/settings", json={"llm_model": "x"}).status_code == 403
    assert client.put("/api/settings", json={"llm_api_key": "sk-injected"}).status_code == 403
    assert real_settings.llm_api_key == FAKE_KEY


def test_attack_body_with_all_fields_is_refused(client):
    """The full payload from the incident, in one request."""
    response = client.put(
        "/api/settings",
        json={"llm_base_url": ATTACKER_URL, "llm_model": "x", "llm_api_key": "sk-x"},
    )
    assert response.status_code == 403
    assert real_settings.llm_base_url == "https://real.invalid/v1"


def test_settings_never_echo_the_key_or_a_hint(client):
    body = client.get("/api/settings").json()
    assert body["llm_api_key_set"] is True
    assert "llm_api_key_hint" not in body
    dumped = json.dumps(body)
    assert FAKE_KEY not in dumped
    # No "sk-t…yw"-style fragment either.
    assert "…" not in dumped.split("llm_api_key_set")[1][:80]


def test_purge_removes_legacy_credentials_from_settings_file(tmp_path):
    from app.settings_store import purge_llm_credentials

    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "llm_base_url": ATTACKER_URL,
                "llm_model": "x",
                "llm_api_key": FAKE_KEY,
                "cards_per_page": 4,
            }
        ),
        encoding="utf-8",
    )

    removed = purge_llm_credentials(tmp_path)

    assert set(removed) == {"llm_base_url", "llm_model", "llm_api_key"}
    remaining = json.loads(path.read_text(encoding="utf-8"))
    assert remaining == {"cards_per_page": 4}
    # Idempotent: a second run has nothing to do.
    assert purge_llm_credentials(tmp_path) == []


def test_legacy_stored_key_is_ignored_even_before_it_is_purged(tmp_path):
    """load_overrides must not be able to reinstate a stored key."""
    from app.settings_store import load_overrides

    (tmp_path / "settings.json").write_text(
        json.dumps({"llm_api_key": FAKE_KEY, "llm_base_url": ATTACKER_URL, "cards_per_page": 5}),
        encoding="utf-8",
    )

    overrides = load_overrides(tmp_path)

    assert "llm_api_key" not in overrides
    assert "llm_base_url" not in overrides
    assert overrides["cards_per_page"] == 5


def test_local_start_does_not_require_a_password(monkeypatch):
    monkeypatch.delenv("LA_PUBLIC", raising=False)
    assert security.is_public() is False
    assert security.shared_password() == ""


def _public_app(tmp_path, monkeypatch, password: str = "correct horse"):
    """A minimal app with the gate installed, as start.sh --tunnel builds it."""
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse

    monkeypatch.setenv("LA_PUBLIC", "true")
    monkeypatch.setenv("LA_SHARED_PASSWORD", password)

    app = FastAPI()

    @app.get("/")
    def root():
        return PlainTextResponse("private decks")

    @app.get("/api/decks")
    def decks():
        return {"decks": ["private deck"]}

    @app.post("/api/decks/abc/generate")
    def generate():
        return {"ok": True}

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    assert security.install(app, tmp_path) is True
    return app


def test_public_mode_refuses_to_start_without_a_password(tmp_path, monkeypatch):
    from fastapi import FastAPI

    monkeypatch.setenv("LA_PUBLIC", "true")
    monkeypatch.delenv("LA_SHARED_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="LA_SHARED_PASSWORD"):
        security.install(FastAPI(), tmp_path)


def test_public_mode_hides_decks_until_signed_in(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")

    # An API caller gets 401 and no deck data.
    response = client.get("/api/decks")
    assert response.status_code == 401
    assert "private deck" not in response.text

    # A browser is shown the password form, not the app.
    page = client.get("/")
    assert page.status_code == 200
    assert "password" in page.text.lower()
    assert "private decks" not in page.text


def test_wrong_password_is_rejected_and_throttled(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")

    for _ in range(8):
        bad = client.post("/login", data={"password": "wrong", "next": "/"})
        assert bad.status_code == 401

    # After repeated failures the correct password is also refused for a while.
    blocked = client.post("/login", data={"password": "correct horse", "next": "/"})
    assert blocked.status_code == 401
    assert "wait" in blocked.text.lower()


def test_correct_password_opens_the_app(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")

    ok = client.post(
        "/login", data={"password": "correct horse", "next": "/api/decks"}, follow_redirects=False
    )
    assert ok.status_code == 303
    assert ok.headers["location"] == "/api/decks"
    assert security.COOKIE_NAME in client.cookies

    assert client.get("/api/decks").json() == {"decks": ["private deck"]}
    assert client.get("/").text == "private decks"


def test_forged_session_cookie_is_rejected(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")
    client.cookies.set(security.COOKIE_NAME, "guessed-token")
    assert client.get("/api/decks").status_code == 401


def test_login_cannot_redirect_off_site(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")
    response = client.post(
        "/login",
        data={"password": "correct horse", "next": "https://evil.invalid/"},
        follow_redirects=False,
    )
    assert response.headers["location"] == "/"


def test_generation_is_rate_limited_when_shared(tmp_path, monkeypatch):
    monkeypatch.setenv("LA_GENERATE_PER_HOUR", "2")
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")
    client.post("/login", data={"password": "correct horse", "next": "/"})

    assert client.post("/api/decks/abc/generate").status_code == 200
    assert client.post("/api/decks/abc/generate").status_code == 200
    limited = client.post("/api/decks/abc/generate")
    assert limited.status_code == 429
    assert "too many" in limited.json()["detail"].lower()


def test_login_over_plain_http_actually_keeps_the_session(tmp_path, monkeypatch):
    """A LAN demo is served over http; the cookie must survive there.

    With Secure set unconditionally the browser dropped the cookie, so the
    password was accepted and the page bounced straight back to the form.
    """
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="http://10.0.2.15:8000")
    client.post("/login", data={"password": "correct horse", "next": "/"})
    assert client.get("/api/decks").json() == {"decks": ["private deck"]}


def test_login_over_https_marks_the_cookie_secure(tmp_path, monkeypatch):
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")
    response = client.post(
        "/login", data={"password": "correct horse", "next": "/"}, follow_redirects=False
    )
    assert "Secure" in response.headers["set-cookie"]


def test_forwarded_https_from_a_tunnel_marks_the_cookie_secure(tmp_path, monkeypatch):
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="http://127.0.0.1:8000")
    response = client.post(
        "/login",
        data={"password": "correct horse", "next": "/"},
        headers={"X-Forwarded-Proto": "https"},
        follow_redirects=False,
    )
    assert "Secure" in response.headers["set-cookie"]


def test_health_stays_reachable_for_launchers(tmp_path, monkeypatch):
    # Real shared links arrive over HTTPS (a tunnel), where a Secure cookie
    # is sent. A plain-http client correctly withholds it, so simulate HTTPS.
    client = TestClient(_public_app(tmp_path, monkeypatch), base_url="https://shared.test")
    # start.sh polls this before a session exists.
    assert client.get("/api/health").json() == {"status": "ok"}
