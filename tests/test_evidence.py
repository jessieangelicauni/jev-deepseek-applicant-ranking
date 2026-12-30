import numpy as np
import pytest

import assessment
from embedding import split_text
from models import Candidate

CV = (
    "Built ETL pipelines using SQL and dbt for the finance team.\n"
    "Developed REST services in Python with FastAPI in production.\n"
    "Core Competencies\n"
    "Python • SQL • Docker • Kubernetes\n"
)


def _cand(text):
    return Candidate(id="c", raw_text=text)


# Fake embedding: the vector depends on the word "production". The tests never load the real model.
@pytest.fixture(autouse=True)
def _no_model(monkeypatch):

    def fake(items, prefix="search_document"):
        if prefix == "search_query":
            return np.array([[1.0, 0.1] for _ in items])
        return np.array([[1.0 if "production" in t else 0.0, 0.1] for t in items])

    monkeypatch.setattr(assessment, "_encode", fake)


def test_splitter_breaks_bullet_lists_into_items():
    parts = split_text("Java • Objective-C • Swift")
    assert parts == ["Java", "Objective-C", "Swift"]


def test_python_evidence_is_never_the_sql_sentence():
    ev = assessment.find_evidence(_cand(CV), "Python")
    assert ev == "Developed REST services in Python with FastAPI in production"


def test_sql_evidence_is_the_sql_sentence():
    ev = assessment.find_evidence(_cand(CV), "SQL")
    assert ev == "Built ETL pipelines using SQL and dbt for the finance team"


def test_skill_not_mentioned_returns_none():
    assert assessment.find_evidence(_cand(CV), "Rust") is None


def test_only_a_list_item_is_used_when_no_explanatory_sentence():
    assert assessment.find_evidence(_cand("Skills\nDocker • Kubernetes\n"), "Docker") == "Docker"


def test_substring_of_another_word_does_not_match():
    assert not assessment.mentions("Wrote JavaScript services", "Java")
    assert assessment.mentions("Wrote Java services", "java")
    assert assessment.mentions("Systems in C++ and C#", "C++")


def test_picks_best_of_several_explanatory_mentions_with_embedding():
    text = "Studied Python in a university course on data.\nShipped Python services to production at scale.\n"
    assert (
        assessment.find_evidence(_cand(text), "Python")
        == "Shipped Python services to production at scale"
    )
