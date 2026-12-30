import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import analyze
import common
import llm_baseline
from models import Candidate, EvaluationCriterion, JobProfile


def test_spearman_perfect_and_reverse():
    assert common.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert common.spearman([4, 3, 2, 1], [10, 20, 30, 40]) == pytest.approx(-1.0)


def test_spearman_constant_is_nan():
    assert np.isnan(common.spearman([1, 1, 1, 1], [1, 2, 3, 4]))


def test_kendall_tau_corrects_for_reference_ties():
    assert common.kendall_tau([1, 2, 3], [1, 1, 2]) == pytest.approx(2 / np.sqrt(6))
    assert common.kendall_tau([3, 2, 1], [1, 1, 2]) == pytest.approx(-2 / np.sqrt(6))
    assert np.isnan(common.kendall_tau([1, 1, 1], [1, 2, 3]))


def test_ndcg_perfect_is_one_and_worse_is_lower():
    ref = [9, 7, 5, 3, 1]
    assert common.ndcg_at_k([5, 4, 3, 2, 1], ref, 5) == pytest.approx(1.0)
    assert common.ndcg_at_k([1, 2, 3, 4, 5], ref, 5) < 1.0


def test_precision_at_k():
    ref = [9, 8, 1, 1, 1, 1]
    assert common.precision_at_k([9, 8, 1, 1, 1, 1], ref, 2) == 1.0
    assert common.precision_at_k([1, 1, 9, 8, 1, 1], ref, 2) == 0.0


def test_percentile_ci_ignores_nan():
    lo, hi = common.percentile_ci([1.0, 2.0, 3.0, float("nan")])
    assert 1.0 <= lo <= hi <= 3.0


def test_baseline_checkpoint_retries_a_windows_file_lock(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text("old", encoding="utf-8")
    pending = tmp_path / "checkpoint.json.tmp"
    pending.write_text("new", encoding="utf-8")
    replace = llm_baseline.os.replace
    delays = []

    def replace_after_lock(source, target):
        if not delays:
            error = PermissionError("checkpoint is temporarily locked")
            error.winerror = 32
            raise error
        replace(source, target)

    monkeypatch.setattr(llm_baseline.os, "replace", replace_after_lock)
    monkeypatch.setattr(llm_baseline, "sleep", delays.append)

    llm_baseline.replace_checkpoint(pending, checkpoint)

    assert delays == [0.1]
    assert checkpoint.read_text(encoding="utf-8") == "new"


def _rubric(n=2):
    crit = [
        EvaluationCriterion(label=f"S{i}", instructions="i", strong="s", partial="p", none="n")
        for i in range(n)
    ]
    return JobProfile(id="j", raw_text="t", evaluation_criteria=crit)


def _score(content, rubric):
    answer = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **request: answer))
    )
    return llm_baseline.evaluate_candidate(client, "test-model", rubric, "cv", max_attempts=1)[0]


def test_candidate_score_is_mean_of_weights(monkeypatch):
    monkeypatch.setattr(
        llm_baseline,
        "cached_chat",
        lambda client, stage, salt="", **request: client.chat.completions.create(),
    )
    content = json.dumps(
        {
            "answers": [
                {"criterion": "S0", "strength": "strong"},
                {"criterion": "S1", "strength": "partial"},
            ]
        }
    )
    assert _score(content, _rubric()) == pytest.approx(0.75)


def test_parse_answers_rejects_incomplete_or_invalid():
    with pytest.raises(ValueError):
        llm_baseline.parse_answers(
            json.dumps({"answers": [{"criterion": "S0", "strength": "strong"}]}), _rubric()
        )
    with pytest.raises(ValueError):
        llm_baseline.parse_answers(
            json.dumps(
                {
                    "answers": [
                        {"criterion": "S0", "strength": "great"},
                        {"criterion": "S1", "strength": "none"},
                    ]
                }
            ),
            _rubric(),
        )


def test_baseline_aligns_reordered_labels_by_criterion_name():
    content = json.dumps(
        {
            "answers": [
                {"criterion": "s1", "strength": "none"},
                {"criterion": "S0", "strength": "strong"},
            ]
        }
    )
    assert llm_baseline.parse_answers(content, _rubric()) == [
        {"requirement": "S0", "evidence_strength": "strong"},
        {"requirement": "S1", "evidence_strength": "none"},
    ]


@pytest.mark.parametrize(
    "labels", [("S0", "S0"), ("S0", "unknown"), ("S0", "S1", "extra"), ("1. S0", "S0")]
)
def test_baseline_rejects_duplicate_unknown_or_extra_criteria(labels):
    content = json.dumps(
        {"answers": [{"criterion": label, "strength": "strong"} for label in labels]}
    )
    with pytest.raises(ValueError):
        llm_baseline.parse_answers(content, _rubric())


def test_baseline_accepts_numbered_criterion_names_from_prompt():
    content = json.dumps(
        {
            "answers": [
                {"criterion": "2. S1", "strength": "none"},
                {"criterion": "1. S0", "strength": "strong"},
            ]
        }
    )
    assert llm_baseline.parse_answers(content, _rubric()) == [
        {"requirement": "S0", "evidence_strength": "strong"},
        {"requirement": "S1", "evidence_strength": "none"},
    ]


def test_baseline_checkpoint_preserves_labels_and_scores(tmp_path):
    rows = [{"job": "j", "rank": 1, "candidate": "c", "score": "0.500000"}]
    assessments = {
        "j": {"c": {"evaluations": [{"requirement": "S0", "evidence_strength": "partial"}]}}
    }
    llm_baseline.save_outputs(tmp_path, rows, assessments, {"model": "test"})
    assert json.loads((tmp_path / "criterion_assessments.json").read_text()) == assessments
    assert "j,1,c,0.500000" in (tmp_path / "llm_baseline.csv").read_text()
    assert not list(tmp_path.glob("*.tmp"))


def test_baseline_retries_invalid_cached_output_with_same_prompt(monkeypatch):
    from types import SimpleNamespace

    calls = []
    outputs = [
        {"answers": [{"criterion": "none", "strength": "none"}]},
        {
            "answers": [
                {"criterion": "S1", "strength": "partial"},
                {"criterion": "S0", "strength": "strong"},
            ]
        },
    ]

    def complete(client, stage, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(outputs[len(calls) - 1]))
                )
            ]
        )

    monkeypatch.setattr(llm_baseline, "cached_chat", complete)
    score, evaluations = llm_baseline.evaluate_candidate(None, "test", _rubric(), "CV")
    assert score == 0.75 and len(evaluations) == 2
    assert calls[0]["messages"] == calls[1]["messages"]
    assert [call["salt"] for call in calls] == ["", "llm-baseline-format-retry-1"]


def test_baseline_exhausted_retries_rejects_incomplete_labels(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def complete(client, stage, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answers": []}'))]
        )

    monkeypatch.setattr(llm_baseline, "cached_chat", complete)
    with pytest.raises(ValueError, match="after 3 attempts"):
        llm_baseline.evaluate_candidate(None, "test", _rubric(), "CV")
    assert len(calls) == 3 and len({call["salt"] for call in calls}) == 3


def test_criterion_comparison_aligns_labels_and_rejects_incomplete_candidates():
    from compare_llm_baseline import criterion_comparison

    jev = {
        "c": {
            "evaluations": [
                {"requirement": "a", "evidence_strength": "strong"},
                {"requirement": "b", "evidence_strength": "partial"},
            ]
        }
    }
    llm = {
        "c": {
            "evaluations": [
                {"requirement": "b", "evidence_strength": "none"},
                {"requirement": "a", "evidence_strength": "strong"},
            ]
        }
    }
    rows, confusion, result = criterion_comparison(jev, llm)
    assert result["agreement"] == 0.5 and result["n"] == 2
    assert confusion[0, 1] == 1 and confusion[2, 2] == 1
    assert rows[0] == ["c", "a", "strong", "strong", 1]
    with pytest.raises(ValueError, match="candidate coverage"):
        criterion_comparison(jev, {})
    with pytest.raises(ValueError, match="criterion sets"):
        criterion_comparison(jev, {"c": {"evaluations": llm["c"]["evaluations"][:1]}})


def test_llm_comparison_report_uses_full_pool_without_holistic_judge(tmp_path, monkeypatch):
    import compare_llm_baseline

    run, baseline_dir, out = tmp_path / "run", tmp_path / "baseline", tmp_path / "report"
    (run / "j").mkdir(parents=True)
    baseline_dir.mkdir()
    assignments = {"a": ["strong", "none"], "b": ["partial", "strong"], "c": ["none", "partial"]}
    assessments = {
        candidate_id: {
            "evaluations": [
                {"requirement": f"r{i}", "evidence_strength": label}
                for i, label in enumerate(labels)
            ]
        }
        for candidate_id, labels in assignments.items()
    }
    (run / "j" / "assessments.json").write_text(json.dumps(assessments), encoding="utf-8")
    (run / "j" / "ranking.json").write_text(
        json.dumps(
            {
                "rankings": [
                    {"candidate_id": "b", "final_score": 0.76},
                    {"candidate_id": "a", "final_score": 0.49},
                    {"candidate_id": "c", "final_score": 0.25},
                ],
                "metrics": {
                    "n_repeats": 3,
                    "repeat_consistency": 1.0,
                    "per_repeat_rankings": [["b", "a", "c"]] * 3,
                },
            }
        ),
        encoding="utf-8",
    )
    llm = json.loads(json.dumps(assessments))
    llm["a"]["evaluations"][1]["evidence_strength"] = "partial"
    llm["b"]["evaluations"][0]["evidence_strength"] = "strong"
    llm["c"]["evaluations"][1]["evidence_strength"] = "none"
    (baseline_dir / "criterion_assessments.json").write_text(
        json.dumps({"j": llm}), encoding="utf-8"
    )
    (baseline_dir / "run_metadata.json").write_text(json.dumps({"model": "test"}), encoding="utf-8")
    (baseline_dir / "llm_baseline.csv").write_text(
        "job,rank,candidate,score\nj,1,b,1.000000\nj,2,a,0.750000\nj,3,c,0.000000\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_llm_baseline.py",
            "--run",
            str(run),
            "--baseline-dir",
            str(baseline_dir),
            "--out",
            str(out),
            "--n-boot",
            "5",
        ],
    )
    compare_llm_baseline.main()
    manifest = json.loads((out / "evaluation_manifest.json").read_text())
    assert manifest["n_role_candidate_pairs"] == 3 and manifest["n_criterion_decisions"] == 6
    assert manifest["label_agreement_micro"] == 0.5
    assert manifest["primary_comparison"] == "jev_hard vs LLM hard-label scoring"
    assert "1.0000" in (out / "ranking_agreement.csv").read_text()
    assert "j,3,3,6,complete" in (out / "coverage.csv").read_text()
    candidate_rankings = list(
        csv.DictReader((out / "candidate_rankings.csv").read_text(encoding="utf-8").splitlines())
    )
    assert [r["candidate"] for r in candidate_rankings] == ["b", "a", "c"]
    assert candidate_rankings[0]["llm_rank"] == "1"


def test_saved_pool_snapshot_preserves_candidate_membership_and_order(tmp_path):
    job_dir = tmp_path / "j"
    job_dir.mkdir()
    (job_dir / "ranking.json").write_text(
        json.dumps(
            {
                "job_profile_id": "j",
                "rankings": [{"candidate_id": "b"}, {"candidate_id": "a"}],
            }
        ),
        encoding="utf-8",
    )
    candidates = [
        Candidate(id=candidate_id, raw_text=candidate_id) for candidate_id in ("a", "b", "outside")
    ]
    pools = llm_baseline.pools_from_run(tmp_path, [_rubric()], candidates)
    assert [c.id for c in pools["j"]] == ["b", "a"]
    with pytest.raises(ValueError, match="CVs from the run not found"):
        llm_baseline.pools_from_run(tmp_path, [_rubric()], candidates[:1])


@pytest.mark.parametrize("ids,job_id", [([], "j"), (["a", "a"], "j"), (["a"], "other")])
def test_saved_pool_snapshot_rejects_invalid_snapshot(tmp_path, ids, job_id):
    job_dir = tmp_path / "j"
    job_dir.mkdir()
    (job_dir / "ranking.json").write_text(
        json.dumps(
            {
                "job_profile_id": job_id,
                "rankings": [{"candidate_id": candidate_id} for candidate_id in ids],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        llm_baseline.pools_from_run(tmp_path, [_rubric()], [Candidate(id="a", raw_text="cv")])


def _toy():
    rng = np.random.default_rng(1)
    candidate_ids = [f"c{i}" for i in range(12)]
    ref = {c: float(i) for i, c in enumerate(candidate_ids)}
    noisy = {c: ref[c] + float(rng.normal(0, 0.5)) for c in candidate_ids}
    inverse = {c: -ref[c] for c in candidate_ids}
    return {"j": ref}, {"jev_final": {"j": noisy}, "bad": {"j": inverse}}


def test_accuracy_ranks_good_method_above_inverse():
    reference, methods = _toy()
    rows, diffs, per_job = analyze.accuracy(methods, reference, n_boot=50, seed=0)
    rho = {r[0]: float(r[2]) for r in rows if r[1] == "spearman"}
    assert rho["jev_final"] > 0.9 and rho["bad"] < -0.9
    d = [x for x in diffs if x[1] == "bad" and x[2] == "spearman"][0]
    assert float(d[3]) > 1.5 and float(d[6]) == 1.0


def test_accuracy_is_reproducible():
    reference, methods = _toy()
    assert (
        analyze.accuracy(methods, reference, 30, 0)[0]
        == analyze.accuracy(methods, reference, 30, 0)[0]
    )


def test_reliability_identical_repeats_gives_tau_one():
    m = {
        "j": {
            "n_repeats": 3,
            "repeat_consistency": 1.0,
            "per_repeat_rankings": [["a", "b", "c", "d"]] * 3,
        }
    }
    assert analyze.reliability(m)[0][3] == "1.0000"


# ---- profil (S, P, N) dan sensitivitas bobot ----
def test_score_profile_sums_to_one_and_falls_back_to_one_hot():
    from assessment import score_profile
    from models import Assessment, RequirementEvaluation

    a = Assessment(
        job_profile_id="j",
        candidate_id="c",
        evaluations=[
            RequirementEvaluation(
                requirement="A",
                evidence="",
                evidence_strength="strong",
                probabilities={"strong": 0.8, "partial": 0.15, "none": 0.05},
            ),
            RequirementEvaluation(
                requirement="B", evidence="", evidence_strength="none", probabilities=None
            ),
        ],
    )
    p = score_profile(a)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["strong"] == pytest.approx(0.4) and p["none"] == pytest.approx(0.525)


def test_crit_probs_one_hot_without_probabilities():
    assert analyze.crit_probs({"evidence_strength": "partial", "probabilities": None}) == {
        "strong": 0.0,
        "partial": 1.0,
        "none": 0.0,
    }


def _write_run(tmp_path, per_candidate):
    job_dir = tmp_path / "j"
    job_dir.mkdir()
    assess = {
        candidate_id: {
            "evaluations": [
                {"requirement": f"r{i}", "evidence_strength": lab, "probabilities": pr}
                for i, (lab, pr) in enumerate(evaluations)
            ]
        }
        for candidate_id, evaluations in per_candidate.items()
    }
    (job_dir / "assessments.json").write_text(json.dumps(assess), encoding="utf-8")
    ranking = {
        "rankings": [{"candidate_id": c, "final_score": 0.5} for c in per_candidate],
        "metrics": {},
    }
    (job_dir / "ranking.json").write_text(json.dumps(ranking), encoding="utf-8")


def test_prob_vs_hard_score(tmp_path):
    strong_some = [
        ("strong", {"strong": 0.9, "partial": 0.1, "none": 0.0}),
        ("none", {"strong": 0.0, "partial": 0.0, "none": 1.0}),
    ]
    _write_run(tmp_path, {"a": strong_some})
    methods, _ = analyze.jev_methods(tmp_path)
    assert methods["jev_prob"]["j"]["a"] == pytest.approx((0.9 + 0.05) / 2)
    assert methods["jev_hard"]["j"]["a"] == pytest.approx(0.5)
    assert set(methods) == {"jev_final", "jev_prob", "jev_hard"}


def test_chance_corrected_metrics_are_zero_for_random_and_one_for_perfect():
    rng = np.random.default_rng(0)
    ref = np.arange(1.0, 41.0)
    assert common.precision_chance_corrected(ref, ref, 5) == pytest.approx(1.0)
    assert common.ndcg_chance_corrected(ref, ref, 10) == pytest.approx(1.0)
    p, n = [], []
    for _ in range(400):
        shuffled = rng.permutation(ref)
        p.append(common.precision_chance_corrected(shuffled, ref, 5))
        n.append(common.ndcg_chance_corrected(shuffled, ref, 10))
    assert abs(np.mean(p)) < 0.06 and abs(np.mean(n)) < 0.06


def test_chance_corrected_precision_is_comparable_across_pool_sizes():

    rng = np.random.default_rng(1)
    for n in (9, 36):
        ref = np.arange(float(n))
        vals = [common.precision_chance_corrected(rng.permutation(ref), ref, 5) for _ in range(600)]
        assert abs(np.mean(vals)) < 0.06


def test_precision_cc_undefined_when_k_covers_pool():
    assert np.isnan(common.precision_chance_corrected([1, 2, 3], [1, 2, 3], 5))


def test_per_job_ci_is_wider_for_smaller_pools():
    rng = np.random.default_rng(3)
    data = {}
    for job, n in (("big", 60), ("small", 8)):
        ref = rng.normal(size=n)
        data[job] = (ref, {"m": ref + rng.normal(0, 0.8, n)})
    rows = analyze.per_job_ci(data, n_boot=300, seed=0, metrics=("spearman",))
    width = {r[0]: float(r[6]) - float(r[5]) for r in rows}
    assert width["small"] > width["big"]
