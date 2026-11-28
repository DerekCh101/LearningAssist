"""The browser may switch AI backends by name, and nothing more.

The point of these tests is the boundary: selecting between two pre-configured
connections is allowed, but the page can never supply an address or a key.
That distinction is what stops a visitor pointing the app at their own server
and receiving the saved key in the Authorization header.
"""
from fastapi.testclient import TestClient

from app.config import active_backend, settings
from app.main import app

client = TestClient(app)


def test_switch_to_local_changes_the_resolved_backend():
    original = settings.llm_backend
    try:
        resp = client.put("/api/settings", json={"llm_backend": "local"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["llm_backend"] == "local"
        assert active_backend()["model"] == settings.llm_local_model
    finally:
        settings.llm_backend = original


def test_unknown_backend_name_is_refused():
    resp = client.put("/api/settings", json={"llm_backend": "not-a-backend"})
    assert resp.status_code == 400
    assert "remote, local" in resp.json()["detail"]


def test_page_may_not_supply_an_address():
    for field in ("llm_base_url", "llm_model", "llm_api_key"):
        resp = client.put("/api/settings", json={field: "http://attacker.example/v1"})
        assert resp.status_code == 403, field


def test_settings_never_echo_a_key():
    body = client.get("/api/settings").json()
    assert "llm_api_key" not in body
    assert set(body) >= {"llm_backend", "llm_backends", "llm_api_key_set"}
    for backend in body["llm_backends"]:
        assert set(backend) == {"name", "model"}


def test_settings_describe_the_active_backend_not_the_remote_default():
    """The panel once showed the remote URL while the local model was active,
    so the same screen contradicted itself in two places."""
    original = settings.llm_backend
    try:
        settings.llm_backend = "local"
        local = client.get("/api/settings").json()
        assert local["llm_model"] == settings.llm_local_model
        assert local["llm_base_url"] == settings.llm_local_base_url

        settings.llm_backend = "remote"
        remote = client.get("/api/settings").json()
        assert remote["llm_model"] == settings.llm_model
        assert remote["llm_base_url"] == settings.llm_base_url
    finally:
        settings.llm_backend = original


def test_unknown_env_backend_falls_back_to_remote():
    # A stale name in .env must not stop the app starting.
    assert active_backend("nonsense")["name"] == "remote"
