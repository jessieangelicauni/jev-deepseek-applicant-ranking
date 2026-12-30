import csv
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np

from assessment import find_evidence
from models import Candidate, EvaluationCriterion, JobProfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from evaluate_review_experiments import evaluate_paths, pair_calibration
from audit_reviewer_coverage import top_weights
from evaluate_shortlist_boundary import evaluate, mean_strength_variance, select_pairs
from summarize_model_comparison import quarter_grid
from compare_controlled_pairs import compare, direct_reference_summary
from review_protocol import prepare, read, shortlist_metrics, summarize_votes, vote_groups, write
from run_local_review_pilot import (
    original_rubric,
    posting_overlap,
    rubric_from_labels,
    technical_posting,
    trigrams,
)
from run_full_workflow_repeats import compare_runs
from run_review_experiments import (
    RequestJournal,
    listwise,
    pair_reliability,
    pools_at_thresholds,
    probability_vector,
    run,
)


def test_shortlist_boundary_pairs_cross_cutoff_share_responses_and_obey_cap():
    base = dict(zip("abcdefghij", (0.90, 0.80, 0.50, 0.49, 0.48, 0.479, 0.47, 0.46, 0.30, 0.20)))
    variance = dict.fromkeys(base, 0.01)
    variance["h"] = 0.22
    requested = []

    def fetch(pairs):
        requested.extend(pairs)
        return dict.fromkeys(pairs, 0.0)

    methods, calls, chosen = evaluate(base, variance, "example", fetch)
    assert calls["probability"] == 0 and calls["margin_1"] == 1
    assert calls["margin_3"] == calls["variance_3"] == calls["random_3"] == 3
    assert chosen["margin"][0] == ("e", "f")
    assert requested == sorted({pair for plan in chosen.values() for pair in plan})
    assert all(a in "cde" and b in "fgh" for a, b in requested)
    assert methods["margin_1"]["f"] > methods["margin_1"]["e"]
    assert methods["variance_3"]["i"] == base["i"]


def test_shortlist_boundary_disabled_between_clusters_and_variance_uses_strength_scale():
    scores = dict(zip("abcdef", (0.9, 0.8, 0.7, 0.6, 0.5, 0.3)))
    assert all(
        not pairs for pairs in select_pairs(scores, dict.fromkeys(scores, 0.2), "role")[1].values()
    )
    assert (
        mean_strength_variance([{"none": 0.5, "partial": 0, "strong": 0.5}, {"partial": 1.0}])
        == 0.125
    )


def test_quarter_grid_preserves_probability_mass_and_breaks_equal_remainders_in_label_order():
    probabilities = np.array([[0.375, 0.375, 0.25], [0.01, 0.34, 0.65], [0, 0, 1]])
    np.testing.assert_equal(
        quarter_grid(probabilities), [[0.5, 0.25, 0.25], [0, 0.25, 0.75], [0, 0, 1]]
    )


def test_gate_audit_divides_credit_across_ties_at_the_cutoff():
    ranks = top_weights({"a": 0.9, "b": 0.9, "c": 0.7, "d": 0.6, "e": 0.6, "f": 0.6, "g": 0.5})
    assert sum(ranks.values()) == pytest.approx(5)
    assert ranks["d"] == ranks["e"] == ranks["f"] == pytest.approx(2 / 3)
    assert ranks["g"] == 0


def test_workflow_replay_counts_reversals_only_for_pairs_clustered_in_both_runs():
    first = {
        "base": {"a": 0.9, "b": 0.8, "c": 0.7},
        "adjusted": {"a": 0.9, "b": 0.8, "c": 0.7},
        "clusters": [["a", "b", "c"]],
    }
    second = {
        "base": {"a": 0.8, "b": 0.9, "c": 0.7},
        "adjusted": {"a": 0.8, "b": 0.9, "c": 0.7},
        "clusters": [["a", "b"], ["c"]],
    }
    audit = compare_runs(first, second)
    assert audit["shared_within_cluster_pairs"] == 1
    assert audit["shared_within_cluster_order_reversals"] == 1
    assert audit["top_five_overlap_final"] == 3


def test_human_cutoff_ties_get_fractional_credit_and_gate_exclusions():
    priorities = {"a": 2, "b": 2, "c": 2, "d": 2, "e": 1, "f": 1, "g": 0}
    pool = ["a", "b", "c", "e", "f", "g"]
    output = shortlist_metrics({cid: priorities[cid] for cid in pool}, priorities, pool)
    assert output["reference_cutoff_ties"] == 2
    assert output["gate_recall_at_k"] == pytest.approx(0.8)
    assert output["precision_at_k"] == pytest.approx(0.8)
    assert output["priority_two_excluded"] == 1
    assert pools_at_thresholds(
        {"a": [0.65, 0.75], "b": [0.7, 0.8]}, [0.64, 0.67], min_skills=2
    ) == {"0.64": ["a", "b"], "0.67": ["b"]}


def test_pilot_compares_same_presentations_and_keeps_explicit_ties():
    key = {"role": "job", "pair": ["a", "b"], "order": 0, "repeat": 0, "left": "a", "right": "b"}
    overall = {**key, "label": "right", "probabilities": {"left": 0.2, "right": 0.8}}
    rubric = {**key, "label": "tie", "probabilities": {"left": 0.1, "right": 0.2, "tie": 0.7}}
    summary = compare([overall], [rubric], {"job": {"a": 0.9, "b": 0.1}})
    assert summary["rubric"]["model_tie_responses"] == 1
    assert summary["rubric"]["agreement"] == 0
    assert direct_reference_summary([rubric], [{**key, "label": "tie"}])["agreement"] == 1
    with pytest.raises(ValueError, match="presented"):
        compare([overall], [{**rubric, "left": "b", "right": "a"}], {"job": {"a": 0.9, "b": 0.1}})


def test_human_ties_preserved_and_vote_share_uses_canonical_orientation(tmp_path):
    manifest = {
        "id": "sample",
        "raters": ["R1", "R2", "R3"],
        "rubrics": {"job": []},
        "tasks": {
            "task": {
                "kind": "pair",
                "role": "job",
                "candidates": ["a", "b"],
                "allowed": ["left", "right", "tie"],
                "criterion": None,
            }
        },
    }
    votes = tmp_path / "votes.csv"
    header = "study_id,rater,task_id,criterion,vote\n"
    votes.write_text(header + "sample,R1,task,,left\nsample,R2,task,,tie\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1 assessor votes"):
        vote_groups(manifest, [votes])
    votes.write_text(
        header + "sample,R1,task,,left\nsample,R2,task,,tie\nsample,R3,task,,tie\n",
        encoding="utf-8",
    )
    (human,) = summarize_votes(manifest, vote_groups(manifest, [votes]))["decisions"]
    assert human["reference"] == "tie"
    reversed_prediction = {
        "role": "job",
        "pair": ["a", "b"],
        "left": "b",
        "right": "a",
        "label": "tie",
        "probabilities": {"left": 0, "right": 1 / 3, "tie": 2 / 3},
    }
    assert (
        pair_calibration([reversed_prediction], {("job", ("a", "b")): human})[
            "brier_to_vote_distribution"
        ]
        == 0
    )
    aligned = [
        {
            "role": "job",
            "pair": ["a", "b"],
            "order": order,
            "left": a,
            "right": b,
            "label": decision,
        }
        for order, (a, b, choices) in enumerate(
            (("a", "b", ["left", "left"]), ("b", "a", ["right", "left"]))
        )
        for decision in choices
    ]
    reliability = pair_reliability(aligned)
    assert reliability["same"] == {
        "n": 2,
        "agreement": 0.5,
        "agreement_cv_bootstrap_ci95": [0.5, 0.5],
    }
    assert reliability["swapped"] == {
        "n": 4,
        "agreement": 0.5,
        "agreement_cv_bootstrap_ci95": [0.5, 0.5],
    }


def test_journal_checkpoints_requests_without_sharing_results_between_repeats(
    tmp_path, monkeypatch
):
    calls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"model": "resolved-version", "id": "response", "value": 0.8}

    def post(*args, **kwargs):
        calls.append(kwargs["json"])
        return Response()

    journal = RequestJournal(tmp_path, "requested-version", 1, {"jev": "test"})
    monkeypatch.setattr(journal.session, "post", post)
    payload = {"model": "requested-version"}

    def validator(raw):
        return raw["value"]

    assert journal.call("jev", payload, ("fixed-input", 1), validator) == 0.8
    assert journal.call("jev", payload, ("fixed-input", 1), validator) == 0.8
    with pytest.raises(RuntimeError, match="budget"):
        journal.call("jev", payload, ("fixed-input", 2), validator)
    assert len(calls) == 1
    assert journal.db.execute("SELECT resolved_model,status FROM attempts").fetchone() == (
        "resolved-version",
        "ok",
    )
    journal.close()


def test_malformed_api_response_is_logged_and_retried(tmp_path, monkeypatch):
    def validate(data):
        return probability_vector(data["probabilities"], ("left", "right"))

    class Response:
        def __init__(self, p):
            self.p = p

        def raise_for_status(self):
            return None

        def json(self):
            return {"model": "resolved-version", "probabilities": self.p}

    responses = iter((Response({"left": 0.9, "right": 0.8}), Response({"left": 0.9, "right": 0.1})))
    journal = RequestJournal(tmp_path, "requested-version", 2, {"jev": "test"})
    monkeypatch.setattr(journal.session, "post", lambda *args, **kwargs: next(responses))
    try:
        assert journal.call("jev", {"model": "requested-version"}, ("test",), validate) == {
            "left": 0.9,
            "right": 0.1,
        }
        assert journal.db.execute(
            "SELECT status,error FROM attempts ORDER BY attempt"
        ).fetchall() == [("failed", "ValueError"), ("ok", None)]
    finally:
        journal.close()


def test_listwise_batches_cover_identical_candidate_pool():
    class FakeJournal:
        def chat(self, system, serialized, tag, validate):
            ids = [item["id"] for item in json.loads(serialized)["applicants"]]
            return validate({"ranking": sorted(ids)})

    job = JobProfile(
        id="role",
        raw_text="Posting",
        evaluation_criteria=[
            EvaluationCriterion(
                label="Skill",
                instructions="Use the evidence",
                strong="Strong",
                partial="Partial",
                none="No",
            )
        ],
    )
    cvs = {f"cv-{id:02d}": "Resume" for id in range(17)}
    result = listwise(FakeJournal(), job, cvs, ("test",))
    assert set(result["relevance"]) == set(cvs)
    assert result["relevance"]["cv-00"] > result["relevance"]["cv-16"]
    with pytest.raises(ValueError, match="Invalid probability"):
        probability_vector({"left": float("nan"), "right": 1}, ("left", "right"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I have never used Python.", None),
        ("I have no experience with Python. I built Java tests.", None),
        ("Python: none", None),
        (
            "I never used Java, but I built a Python API.",
            "I never used Java, but I built a Python API",
        ),
    ],
)
def test_excerpt_excludes_an_explicit_denial_of_the_target_skill(text, expected):
    assert find_evidence(Candidate(id="probe", raw_text=text), "Python") == expected


def test_failed_requests_are_retried_and_kept_in_the_journal(tmp_path, monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            answer = "yes" if len(calls) == 2 else "bad"
            return {"model": "test-model", "answer": answer, "usage": {"prompt_tokens": 12}}

    def post(url, **request):
        calls.append(request)
        return Response()

    def validate(response):
        if response["answer"] != "yes":
            raise ValueError("Invalid response")
        return "yes"

    journal = RequestJournal(tmp_path, "test-model", 2, {"deepseek": "test-key"})
    try:
        monkeypatch.setattr(journal.session, "post", post)
        payload = {"model": "test-model", "temperature": 0}
        assert journal.call("deepseek", payload, ("test",), validate) == "yes"
        assert [request["json"] for request in calls] == [payload, payload]
        saved = journal.db.execute(
            "SELECT attempt, status FROM attempts ORDER BY attempt"
        ).fetchall()
        assert saved == [(1, "failed"), (2, "ok")]
    finally:
        journal.close()


def test_posting_deduplication_disregards_formatting_and_added_headings():
    original = trigrams("We need SQL and Python for reporting and warehouse automation.")
    wrapped = trigrams(
        "Job Description:\nwe need SQL and Python for reporting and warehouse automation."
    )
    different = trigrams("Configure routers and support site reliability for distributed systems.")
    assert posting_overlap(original, wrapped) == 1
    assert posting_overlap(original, different) == 0
    rubric = rubric_from_labels(["SQL", "Python"])
    assert [criterion.label for criterion in rubric] == ["SQL", "Python"]
    assert all(
        criterion.label in criterion.strong and criterion.label in criterion.none
        for criterion in rubric
    )


def test_heldout_posting_removes_benefit_and_policy_sections():
    posting = (
        "Company overview.\n\n**Requirements**\n* SQL and Tableau\n* Python\n\n"
        "Our compensation structure includes bonuses.\n"
        "We offer comprehensive benefits including health and disability programs."
    )
    assert technical_posting(posting) == "* SQL and Tableau\n* Python"


def test_original_refresh_replays_the_archived_extraction_prompt():
    from extraction import _JOB_SYSTEM

    job = JobProfile(id="role", raw_text="Job requires SQL")
    expected = rubric_from_labels(["SQL"])

    class Journal:
        def chat(self, system, user, tag, validator):
            assert system == _JOB_SYSTEM
            assert user == "Job Posting:\nJob requires SQL"
            assert tag == ("original-extraction", "role", 1)
            return validator(
                {
                    "reasoning": "SQL is listed.",
                    "evaluation_criteria": [c.model_dump() for c in expected],
                }
            )

    assert original_rubric(Journal(), job, 1) == expected


def test_controlled_pair_end_to_end_with_mock_api_and_assessor_fixture(tmp_path, monkeypatch):
    import pipeline
    import requests

    cv = [Candidate(id=f"cv-{i}", raw_text=f"Example CV {i}") for i in range(5)]
    job = JobProfile(id="example-role", raw_text="Example posting")
    monkeypatch.setattr(pipeline, "load_candidates", lambda path: cv)
    monkeypatch.setattr(pipeline, "load_job_profiles", lambda path: [job])
    monkeypatch.setenv("CANDIDATE_RANKING_JEV_API_KEY", "mock")
    checked = tmp_path / "rubrics.json"
    write(
        checked,
        {
            job.id: {
                "checked_by": ["checker-1", "checker-2"],
                "approved": True,
                "criteria": [
                    {
                        "label": "Skill",
                        "instructions": "Use the evidence",
                        "strong": "Strong",
                        "partial": "Some",
                        "none": "No",
                    }
                ],
            }
        },
    )
    study = tmp_path / "annotation"
    prepare(study, checked, 1, 2026, dataset_root=tmp_path)
    manifest = read(study / "private_manifest.json")
    vote_files = sorted(study.glob("votes_*.csv"))
    for path in vote_files:
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fieldnames, rows = reader.fieldnames, list(reader)
        for row in rows:
            kind = manifest["tasks"][row["task_id"]]["kind"]
            row["vote"] = {"criterion": "partial", "shortlist": "1", "pair": "tie"}[kind]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    human = summarize_votes(manifest, vote_groups(manifest, vote_files))
    assert all(v["rate"] == 1 for v in human["agreement"].values())

    calls = []

    class MockResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "model": "mock-release",
                "answers": {
                    "fit": {
                        "type": "choice",
                        "choice": "tie",
                        "probabilities": {"left": 0, "right": 0, "tie": 1},
                    }
                },
            }

    def post(_session, _url, *, json, **kwargs):
        calls.append(json)
        return MockResponse()

    monkeypatch.setattr(requests.Session, "post", post)
    experiment = tmp_path / "pair"
    args = SimpleNamespace(
        dataset_root=tmp_path,
        roles=None,
        checked_rubrics=checked,
        pair_count=1,
        seed=2026,
        scenario="pair",
        repeats=2,
        thresholds=[0.67],
        execute=True,
        out=experiment,
        jev_model="mock-jev",
        deepseek_model="mock",
        request_budget=4,
    )
    run(args)
    run(args)
    assert len(calls) == 4
    assert sorted(Counter(json.dumps(payload) for payload in calls).values()) == [2, 2]
    result = evaluate_paths([experiment], human, {})["experiments"]["pair"]
    assert result["paired_calibration"]["brier_to_vote_distribution"] == 0
    assert result["request_counts"] == [
        {
            "provider": "jev",
            "requested_model": calls[0]["model"],
            "resolved_model": "mock-release",
            "status": "ok",
            "n": 4,
        }
    ]

    import run_review_experiments

    monkeypatch.setenv("CANDIDATE_RANKING_DEEPSEEK_API_KEY", "mock")
    monkeypatch.setattr(
        run_review_experiments, "gate_scores", lambda job, cvs: {cid: [0.8] for cid in cvs}
    )

    class RankingResponse(MockResponse):
        def __init__(self, request):
            self.request = request

        def json(self):
            if "questions" in self.request:
                answers = {}
                for key, q in self.request["questions"].items():
                    option = next(iter(q["criteria"]))
                    answers[key] = {
                        "type": "choice",
                        "choice": option,
                        "probabilities": {name: int(name == option) for name in q["criteria"]},
                    }
                return {"model": "fixture-jev", "answers": answers}
            system, user = (item["content"] for item in self.request["messages"])
            if "Extract an evaluation rubric" in system:
                content = {
                    "reasoning": "Example",
                    "evaluation_criteria": human["checked_rubric"][job.id],
                }
            elif "Rank applicants" in system:
                content = {"ranking": sorted(item["id"] for item in json.loads(user)["applicants"])}
            else:
                content = {
                    "answers": {
                        "criterion_0_evidence_strength": {"strong": 1, "partial": 0, "none": 0}
                    }
                }
            return {
                "model": "fixture-ar",
                "choices": [{"message": {"content": json.dumps(content)}}],
            }

    monkeypatch.setattr(requests.Session, "post", lambda *_, json, **kw: RankingResponse(json))
    scenarios = ("compare", "fixed", "refreshed")
    for scenario in scenarios:
        args.scenario, args.out, args.request_budget = scenario, tmp_path / scenario, 100
        run(args)
    report = evaluate_paths([tmp_path / scenario for scenario in scenarios], human, {})
    quality = report["experiments"]["compare"]["roles"]["example-role/0"]["thresholds"]["0.67"]
    assert {
        "autoregressive",
        "lexical",
        "listwise",
        "probability",
        "tournament",
        "hard",
    } == quality.keys()
    assert all(row["gate_recall_at_k"] == 1 for row in quality.values())
    assert (
        report["fixed_vs_refreshed"]["fixed/refreshed"]["example-role/0.67"][0]["entered"][
            "tournament"
        ]
        == 0
    )
