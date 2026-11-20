import json
import os
import stat

from app.settings_store import (
    apply_overrides,
    load_overrides,
    save_overrides,
    settings_file,
)


def test_save_and_load_roundtrip(tmp_path):
    save_overrides(tmp_path, {"llm_model": "m1", "llm_api_key": "secret", "junk": 1})
    loaded = load_overrides(tmp_path)
    assert loaded == {"llm_model": "m1", "llm_api_key": "secret"}
    assert "junk" not in settings_file(tmp_path).read_text()


def test_missing_file_returns_empty(tmp_path):
    assert load_overrides(tmp_path) == {}


def test_corrupt_file_returns_empty(tmp_path):
    settings_file(tmp_path).write_text("{not json", encoding="utf-8")
    assert load_overrides(tmp_path) == {}


def test_key_file_permissions(tmp_path):
    save_overrides(tmp_path, {"llm_api_key": "x"})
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
