import numpy as np
import pytest

import pool
from models import Candidate, EvaluationCriterion, JobProfile
from pool import matched_labels, select_pool


# Fake embedding: fixed vectors for a few phrases and labels, and zero vectors (similar to nothing)
# for the rest.
VEC = {
    "sql": [1.0, 0.0, 0.0],
    "sqlite": [0.95, 0.31, 0.0],
    "ci/cd": [0.0, 1.0, 0.0],
    "ci": [0.0, 0.9, 0.44],
    "kubernetes": [0.0, 0.0, 1.0],
    "css": [0.2, 0.0, 0.0],
}


def _fake(items):
    return np.array([VEC.get(str(x).lower(), [0.0, 0.0, 0.0]) for x in items], dtype=float)


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    monkeypatch.setattr(pool, "embed_queries", _fake)
    monkeypatch.setattr(pool, "embed_phrases", _fake)


def _rubric(*labels):
    crit = [
        EvaluationCriterion(label=l, instructions="i", strong="s", partial="p", none="n")
        for l in labels
    ]
    return JobProfile(id="j", raw_text="t", evaluation_criteria=crit)


def _cv(candidate_id, text):
    return Candidate(id=candidate_id, raw_text=text)


RUBRIC = _rubric("Python", "SQL", "Airflow", "Docker", "C++")


def count_skill_matches(rubric, cv_text, threshold=None):
    labels = [criterion.label for criterion in rubric.evaluation_criteria]
    return len(matched_labels(labels, pool.embed_queries(labels), cv_text, threshold))


def test_counts_whole_word_case_insensitive_matches():
    assert count_skill_matches(RUBRIC, "I use python, sql and AIRFLOW daily") == 3
    assert count_skill_matches(RUBRIC, "JavaScript and Postgres only") == 0
    assert count_skill_matches(RUBRIC, "Systems in C++ with Docker") == 2


def test_similar_phrase_counts_as_match():
    r = _rubric("SQL", "CI/CD", "Kubernetes")
    assert count_skill_matches(r, "Worked with SQLite, CI pipelines, Kubernetes") == 3
    assert count_skill_matches(r, "Styled pages in CSS only") == 0


def test_unrelated_phrase_below_threshold_is_not_a_match():
    assert count_skill_matches(_rubric("SQL"), "I know CSS") == 0
    assert count_skill_matches(_rubric("SQL"), "I know CSS", threshold=0.1) == 1


def test_pool_requires_minimum_matches_and_keeps_order():
    cands = [
        _cv("a", "Python SQL Airflow"),
        _cv("b", "Python only"),
        _cv("c", "Docker Python SQL"),
        _cv("d", "nothing"),
    ]
    assert [c.id for c in select_pool(RUBRIC, cands, min_matches=3)] == ["a", "c"]


def test_pool_includes_cv_matched_through_similar_phrases():
    r = _rubric("SQL", "CI/CD", "Docker")
    cands = [_cv("a", "SQLite, CI, Docker"), _cv("b", "Docker only")]
    assert [c.id for c in select_pool(r, cands, min_matches=3)] == ["a"]


def test_pool_max_n_takes_first_matching():
    cands = [_cv(str(i), "Python SQL Docker") for i in range(5)]
    assert [c.id for c in select_pool(RUBRIC, cands, 3, max_candidates=2)] == ["0", "1"]


def test_pool_requirement_shrinks_for_small_rubrics():
    small = _rubric("Python", "SQL")
    assert [c.id for c in select_pool(small, [_cv("a", "Python SQL")], min_matches=3)] == ["a"]
    assert select_pool(small, [_cv("b", "Python")], min_matches=3) == []


def test_threshold_can_be_set_by_env_and_defaults_to_070(monkeypatch):
    monkeypatch.delenv("CANDIDATE_RANKING_POOL_THRESHOLD", raising=False)
    assert pool.similarity_threshold() == pytest.approx(0.70)
    monkeypatch.setenv("CANDIDATE_RANKING_POOL_THRESHOLD", "0.65")
    assert pool.similarity_threshold() == pytest.approx(0.65)


def test_env_threshold_changes_which_phrases_match(monkeypatch):
    VEC["x-near"] = [0.68, 0.7332, 0.0]
    VEC["x-label"] = [1.0, 0.0, 0.0]
    r = _rubric("X-Label")
    monkeypatch.delenv("CANDIDATE_RANKING_POOL_THRESHOLD", raising=False)
    assert count_skill_matches(r, "X-Near here") == 0
    monkeypatch.setenv("CANDIDATE_RANKING_POOL_THRESHOLD", "0.65")
    assert count_skill_matches(r, "X-Near here") == 1
