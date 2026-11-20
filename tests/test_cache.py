import json

from app.nlp.cache import ResponseCache


def test_key_is_stable_and_ordered():
    a = ResponseCache.make_key({"x": 1, "y": 2})
    b = ResponseCache.make_key({"y": 2, "x": 1})
    assert a == b
    assert a != ResponseCache.make_key({"x": 1, "y": 3})


def test_put_get_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path, enabled=True)
    key = ResponseCache.make_key({"prompt": "hello"})
    assert cache.get(key) is None
    cache.put(key, "world", meta={"model": "m"})
    assert cache.get(key) == "world"
    stored = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert stored["meta"]["model"] == "m"


def test_disabled_cache_is_noop(tmp_path):
    cache = ResponseCache(tmp_path, enabled=False)
    key = ResponseCache.make_key({"prompt": "hello"})
    cache.put(key, "world")
    assert cache.get(key) is None
    assert not list(tmp_path.rglob("*.json"))


def test_corrupt_entry_is_ignored(tmp_path):
    cache = ResponseCache(tmp_path, enabled=True)
    key = ResponseCache.make_key({"prompt": "x"})
    path = cache._path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert cache.get(key) is None
