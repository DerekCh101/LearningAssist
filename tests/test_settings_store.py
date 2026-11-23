import os
import stat

from app.settings_store import (
    apply_overrides,
    load_overrides,
    save_overrides,
    settings_file,
)


def test_save_and_load_roundtrip(tmp_path):
    save_overrides(tmp_path, {"cards_per_page": 4, "junk": 1})
    loaded = load_overrides(tmp_path)
    assert loaded == {"cards_per_page": 4}
    assert "junk" not in settings_file(tmp_path).read_text()


def test_ai_endpoint_and_key_are_never_persisted(tmp_path):
    """Credentials live in the environment only; saving them must be a no-op.

    Accepting them over HTTP let any visitor repoint the model URL and receive
    the key in the Authorization header.
    """
    save_overrides(
        tmp_path,
        {"llm_model": "m1", "llm_base_url": "http://attacker.invalid/v1", "llm_api_key": "secret"},
    )
    assert load_overrides(tmp_path) == {}
    written = settings_file(tmp_path).read_text()
    assert "secret" not in written
    assert "attacker" not in written


def test_missing_file_returns_empty(tmp_path):
    assert load_overrides(tmp_path) == {}


def test_corrupt_file_returns_empty(tmp_path):
    settings_file(tmp_path).write_text("{not json", encoding="utf-8")
    assert load_overrides(tmp_path) == {}


def test_settings_file_permissions(tmp_path):
    save_overrides(tmp_path, {"cards_per_page": 2})
    mode = stat.S_IMODE(os.stat(settings_file(tmp_path)).st_mode)
    assert mode & 0o077 == 0  # no group/other access


def test_apply_overrides_sets_attributes():
    class S:
        llm_model = "default"
        other = 1

    s = S()
    apply_overrides(s, {"llm_model": "new", "missing": 2})
    assert s.llm_model == "new"
    assert not hasattr(s, "missing")
