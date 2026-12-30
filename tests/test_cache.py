from pydantic import BaseModel
from cache import load_or_compute


class _M(BaseModel):
    val: str


def test_miss_calls_compute(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return _M(val="hello")

    result = load_or_compute(tmp_path, "k", _M, "input", compute)
    assert result.val == "hello"
    assert calls == [1]


def test_hit_skips_compute(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return _M(val="hello")

    load_or_compute(tmp_path, "k", _M, "input", compute)
    result = load_or_compute(tmp_path, "k", _M, "input", compute)
    assert result.val == "hello"
    assert calls == [1]


def test_input_change_invalidates(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return _M(val="hello")

    load_or_compute(tmp_path, "k", _M, "input_a", compute)
    load_or_compute(tmp_path, "k", _M, "input_b", compute)
    assert calls == [1, 1]


def test_creates_directory(tmp_path):
    subdir = tmp_path / "nested" / "cache"
    load_or_compute(subdir, "k", _M, "x", lambda: _M(val="v"))
    assert (subdir / "k.json").exists()


def test_corrupt_cache_recomputes(tmp_path):
    (tmp_path / "k.json").write_text("not json", encoding="utf-8")
    result = load_or_compute(tmp_path, "k", _M, "x", lambda: _M(val="v"))
    assert result.val == "v"
