"""Publish and verify a compact Jev–DeepSeek replay without CV text or provider credentials."""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from common import ROOT
from review_protocol import read
from run_review_experiments import listwise_batches
from summarize_model_comparison import (
    FRESH,
    GATE,
    LABELS,
    LIVE,
    REFERENCE,
    REPORT,
    agreement_ci,
    as_vectors,
    expected,
    ranks,
)

OUT = ROOT / "results/reviewer_protocol/model_comparison_replay.json.gz"


def public_records():
    """Build the public data with made-up CV names."""
    summary = read(REPORT)
    gate = read(GATE)["roles"]
    archive = read(REFERENCE / "criterion_assessments.json")
    private_ids = sorted(
        {
            candidate_id
            for role_gate in gate.values()
            for candidate_id in role_gate["thresholds"]["0.64"]["pool"]
        }
    )
    random.Random(20261217).shuffle(private_ids)
    public_ids = {
        candidate_id: f"study-{number:03d}" for number, candidate_id in enumerate(private_ids, 1)
    }
    output = {"labels": list(LABELS), "models": ["jev-1.14.0", "deepseek-flash"], "roles": {}}
    output["cv_resampling_order"] = [
        public_ids[candidate_id]
        for candidate_id in sorted(
            {candidate_id for role in archive.values() for candidate_id in role}
        )
    ]
    for role, result in summary["roles"].items():
        folder = LIVE / role
        candidate_ids = sorted(archive[role])
        deepseek_runs = [read(folder / f"assessment_{repeat}.json") for repeat in range(2)]
        jev_runs = [read(FRESH / role / f"{repeat}.json")["assessment"] for repeat in range(2)]
        extra_answers = read(folder / "gate_expansion/assessments.json")
        pools_by_threshold = {
            threshold: set(row["pool"]) for threshold, row in gate[role]["thresholds"].items()
        }
        order_lists = read(folder / "listwise.json")
        batches = listwise_batches(candidate_ids, ("all-roles-listwise", role))

        def encode(jev_answers, deepseek_answers):
            """Turn both models' answers into short lists of numbers."""
            jev_labels, deepseek_labels, jev_probabilities, deepseek_probabilities = as_vectors(
                jev_answers, deepseek_answers, result["criterion_count"]
            )
            return {
                "jev_labels": [LABELS.index(label) for label in jev_labels],
                "deepseek_labels": [LABELS.index(label) for label in deepseek_labels],
                "jev_probabilities": jev_probabilities.tolist(),
                "deepseek_probabilities": deepseek_probabilities.tolist(),
            }

        observations = {}
        for candidate_id in [*candidate_ids, *extra_answers]:
            if candidate_id in archive[role]:
                row = {
                    "archived_deepseek_labels": [
                        LABELS.index(item["evidence_strength"])
                        for item in archive[role][candidate_id]["evaluations"]
                    ],
                    "runs": [
                        encode(jev_answers[candidate_id], deepseek_answers[candidate_id])
                        for jev_answers, deepseek_answers in zip(
                            jev_runs, deepseek_runs, strict=True
                        )
                    ],
                }
            else:
                row = {
                    "runs": [
                        encode(
                            extra_answers[candidate_id]["jev"],
                            extra_answers[candidate_id]["deepseek"],
                        )
                    ]
                }
            observations[public_ids[candidate_id]] = {
                **row,
                "gates": [
                    threshold
                    for threshold, selected in pools_by_threshold.items()
                    if candidate_id in selected
                ],
            }
        lists = [
            {
                "presented": [public_ids[candidate_id] for candidate_id in presented],
                "ranked": [public_ids[candidate_id] for candidate_id in response],
            }
            for presented, response in zip(batches, order_lists["lists"], strict=True)
        ]
        output["roles"][role] = {
            "observations": dict(sorted(observations.items())),
            "listwise": lists,
            "listwise_relevance": {
                public_ids[candidate_id]: value
                for candidate_id, value in order_lists["relevance"].items()
            },
            "assessment_journal": result["journal"],
            "gate_journal": summary["gate"]["roles"][role]["journal"],
        }
    return output


def verify(public_data, summary):
    """Recalculate the paper's numbers from the public data and check them."""
    counts = Counter()
    by_cv = defaultdict(Counter)
    threshold_ranks = {threshold: [] for threshold in summary["gate"]["thresholds"]}
    matrices = [[0] * len(LABELS) for _ in LABELS]
    for role, record in public_data["roles"].items():
        comparisons = {threshold: ({}, {}) for threshold in threshold_ranks}
        full_runs = [({}, {}), ({}, {})]
        for candidate_id, observation in record["observations"].items():
            if len(observation["runs"]) == 2:
                for run, (scores_jev, scores_ds) in zip(
                    observation["runs"], full_runs, strict=True
                ):
                    scores_jev[candidate_id] = expected(np.array(run["jev_probabilities"]))
                    scores_ds[candidate_id] = expected(np.array(run["deepseek_probabilities"]))
                    for first_values, second_values in zip(
                        run["jev_labels"], run["deepseek_labels"], strict=True
                    ):
                        counts.update(matched=int(first_values == second_values), judgments=1)
                        by_cv[candidate_id].update(
                            matched=int(first_values == second_values), judgments=1
                        )
                        matrices[first_values][second_values] += 1
                first, second = observation["runs"]
                for key in ("jev", "deepseek"):
                    first_values, second_values = (run[f"{key}_labels"] for run in (first, second))
                    match_count = sum(
                        first_label == second_label
                        for first_label, second_label in zip(
                            first_values, second_values, strict=True
                        )
                    )
                    counts[f"{key}_repeat_matches"] += match_count
                    by_cv[candidate_id]["repeat_delta"] += (
                        match_count if key == "jev" else -match_count
                    )
                by_cv[candidate_id]["repeat_judgments"] += len(first["jev_labels"])
            first = observation["runs"][0]
            for gate in observation["gates"]:
                first_values, second_values = comparisons[gate]
                first_values[candidate_id] = expected(np.array(first["jev_probabilities"]))
                second_values[candidate_id] = expected(np.array(first["deepseek_probabilities"]))
        for threshold, scores in comparisons.items():
            threshold_ranks[threshold].append(ranks(*scores)["spearman"])
        for run, reported in zip(
            full_runs, summary["roles"][role]["cross_model_ranks"], strict=True
        ):
            assert all(abs(value - reported[key]) < 1e-12 for key, value in ranks(*run).items())
        assert len(record["listwise"]) == summary["roles"][role]["listwise_calls"]
        assert all(
            set(observation["presented"]) == set(observation["ranked"])
            for observation in record["listwise"]
        )
    assert all(counts[key] == summary["overall_counts"][key] for key in counts)
    assert matrices == summary["confusion_jev_rows_deepseek_columns"]
    order = public_data["cv_resampling_order"]
    assert set(order) == set(by_cv) and len(order) == len(by_cv)
    for name, measure, denominator in (
        ("model_label_agreement", "matched", "judgments"),
        ("jev_minus_deepseek_repeat_agreement", "repeat_delta", "repeat_judgments"),
    ):
        assert (
            agreement_ci(by_cv, measure, denominator, order) == summary["ci_95_cv_bootstrap"][name]
        )
    for gate, values in threshold_ranks.items():
        assert abs(mean(values) - summary["gate"]["thresholds"][gate]["spearman"]) < 1e-12


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if not args.verify_only:
        payload = json.dumps(
            public_records(), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
        temporary = OUT.with_suffix(".gz.tmp")
        temporary.write_bytes(gzip.compress(payload, mtime=0))
        temporary.replace(OUT)
    with gzip.open(OUT, "rt", encoding="utf-8") as handle:
        verify(json.load(handle), read(REPORT))
    print("PASS: public records reproduce the criterion confusion matrix and gate rank agreement.")
