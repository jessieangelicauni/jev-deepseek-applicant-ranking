import json
from types import SimpleNamespace as N

import pytest

import api_cache
import jev_client
from jev_client import JevClient
from models import JevQuestion


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CANDIDATE_RANKING_API_CACHE_DIR", str(tmp_path / "api"))
    monkeypatch.delenv("CANDIDATE_RANKING_API_CACHE", raising=False)
    yield


def _fake_post(calls):
    def post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        return N(
            raise_for_status=lambda: None,
            json=lambda: {
                "answers": {
                    "q": {
                        "type": "choice",
                        "choice": "strong",
                        "confidence": 0.9,
                        "probabilities": {"strong": 0.9, "partial": 0.1, "none": 0.0},
                    }
                }
            },
        )

    return post


def _q():
    return [JevQuestion(key="q", kind="choice", instructions="i", criteria={"strong": "s"})]


def test_jev_second_identical_call_is_free(monkeypatch):
    calls = []
    monkeypatch.setattr(jev_client.requests, "post", _fake_post(calls))
    jev = JevClient("t")
    a = jev.evaluate("cv text", _q(), stage="assessment")
    b = jev.evaluate("cv text", _q(), stage="assessment")
    assert len(calls) == 1
    assert a[0].model_dump() == b[0].model_dump()


def test_jev_changed_input_is_a_miss(monkeypatch):
    calls = []
    monkeypatch.setattr(jev_client.requests, "post", _fake_post(calls))
    jev = JevClient("t")
    jev.evaluate("cv one", _q())
    jev.evaluate("cv two", _q())
    assert len(calls) == 2


def test_salt_keeps_repeats_independent(monkeypatch):
    calls = []
    monkeypatch.setattr(jev_client.requests, "post", _fake_post(calls))
    jev = JevClient("t")
    jev.evaluate("same", _q(), salt="repeat-0")
    jev.evaluate("same", _q(), salt="repeat-1")
    jev.evaluate("same", _q(), salt="repeat-0")
    assert len(calls) == 2


def test_cache_can_be_disabled(monkeypatch):
    monkeypatch.setenv("CANDIDATE_RANKING_API_CACHE", "off")
    calls = []
    monkeypatch.setattr(jev_client.requests, "post", _fake_post(calls))
    jev = JevClient("t")
    jev.evaluate("x", _q())
    jev.evaluate("x", _q())
    assert len(calls) == 2


def test_failed_call_is_not_cached(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(jev_client.requests, "post", boom)
    jev = JevClient("t")
    with pytest.raises(RuntimeError):
        jev.evaluate("x", _q())
    calls = []
    monkeypatch.setattr(jev_client.requests, "post", _fake_post(calls))
    jev.evaluate("x", _q())
    assert len(calls) == 1


def test_deepseek_cached_chat():
    n = []

    def create(**kw):
        n.append(kw)
        return N(
            choices=[N(message=N(content=json.dumps({"skills": []})))],
            usage=N(prompt_tokens=100, completion_tokens=20),
        )

    client = N(chat=N(completions=N(create=create)))
    kw = dict(model="m", messages=[{"role": "user", "content": "hi"}], temperature=0)
    a = api_cache.cached_chat(client, "cv_extraction", **kw)
    b = api_cache.cached_chat(client, "cv_extraction", **kw)
    assert len(n) == 1
    assert a.choices[0].message.content == b.choices[0].message.content
