"""Replay the review analyses from the frozen experiment without contacting APIs."""

import csv
import itertools
import json
import statistics
from collections import Counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.stats import kendalltau

from analyze import jev_methods, read_scores_csv
from assessment import mentions
from common import METRICS, ROOT, spearman
from models import Assessment
from ranking import TIE_GAP, group_ties, rank_candidates

RUN = ROOT / "runs/run-t067-r3"
BASELINE = ROOT / "results/llm_baseline_t067"
OUT = ROOT / "results/llm_comparison_t067"
REPEATS = (0, 1, 2)
METHODS = ("lexical", "hard", "prob", "r1", "r2", "r3", "pooled")
METRIC_NAMES = ("spearman", "ndcg@5", "p@5", "ndcg@5_cc", "p@5_cc")


def read_json(path):
    """Read one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


class SavedPairResponses:
    """Pretend to be Jev by answering with saved pair results."""

    def __init__(self, outcomes, indices, source_text=None, archive=None):
        """Remember the saved answers and which repeats to use."""
        self.outcomes = outcomes
        self.indices = indices
        self.source_text = source_text
        self.archive = archive
        self.order = {}
        self.cached = Counter()

    def evaluate(self, state, questions, stage, salt):
        """Return the saved answer for one pair and check it against the archive."""
        assert stage == "pairwise" and len(questions) == 1
        first_cv, second_cv = state.split("\n\nCANDIDATE A:\n")[1].split("\n\nCANDIDATE B:\n")
        pair = "||".join(sorted((first_cv, second_cv)))
        index = self.indices[int(salt.removeprefix("repeat-"))]
        winner, probability = self.outcomes[pair][index]
        self.order[pair, index] = (first_cv, second_cv)
        label = "A" if winner == first_cv else "B"
        if self.archive is not None:
            from api_cache import make_key
            from jev_client import build_request

            prefix = state.split("\n\nCANDIDATE A:\n")[0]
            source = f"{prefix}\n\nCANDIDATE A:\n{self.source_text[first_cv]}\n\nCANDIDATE B:\n{self.source_text[second_cv]}"
            key = make_key("jev", build_request(source, questions), salt)
            name = f"jev/{key}.json"
            if name in self.archive.NameToInfo:
                (answer,) = json.loads(self.archive.read(name))["answers"]
                archived = answer.get("probabilities") or {}
                saved_probability = archived.get(answer["value"], (1 + answer["confidence"]) / 2)
                assert answer["value"] == label and abs(saved_probability - probability) < 1e-12
                if set(archived) == {"A", "B"}:
                    assert all(0 <= value <= 1 for value in archived.values())
                    assert abs(sum(archived.values()) - 1) < 1e-12
                    self.cached["pair_full_vector"] += 1
                else:
                    self.cached["pair_incomplete_vector"] += 1
            else:
                self.cached["pair_archive_missing"] += 1
        return [SimpleNamespace(value=label, probabilities={label: probability})]


def analysis():
    """Replay the saved experiment and calculate every review number."""
    # These helpers parse local PDFs and reproduce payloads. No client is constructed.
    from api_cache import make_key
    from extraction import _JOB_SYSTEM
    from llm_baseline import _SYSTEM, build_prompt, load_cached_rubric, parse_answers
    from pipeline import load_candidates, load_job_profiles

    reference = read_scores_csv(BASELINE / "llm_baseline.csv")
    methods, metrics = jev_methods(RUN)
    baseline = read_json(BASELINE / "criterion_assessments.json")
    raw_cvs = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    postings = {job.id: job.raw_text for job in load_job_profiles(ROOT / "job-profile")}
    report = {"roles": {}, "cache": {}, "criterion": {}, "pairwise": {}}
    shortlist_rows, records, criterion_records, baseline_attempts = [], [], [], []
    order_counts = Counter()
    cache_counts = Counter()
    matched_rubric = Counter()
    all_roles = {}
    with ZipFile(ROOT / "api-cache.zip") as archive:
        for role, reference_by_candidate in sorted(reference.items()):
            rubric = load_cached_rubric(role)
            saved_assessments = read_json(RUN / role / "assessments.json")
            assessments = {
                key: Assessment.model_validate(value) for key, value in saved_assessments.items()
            }
            job = SimpleNamespace(id=role, raw_text=postings[role])
            base_scores = {
                row["candidate_id"]: row["criterion_score"]
                for row in read_json(RUN / role / "ranking.json")["rankings"]
            }
            base_scores = {candidate: base_scores[candidate] for candidate in assessments}
            clusters = group_ties(base_scores, TIE_GAP)
            winners = metrics[role]["pair_winners"]
            probabilities = metrics[role]["pair_confidences"]
            outcomes = {
                pair: list(zip(winners[pair], probabilities[pair], strict=True)) for pair in winners
            }
            assert outcomes.keys() == {
                "||".join(sorted(pair))
                for cluster in clusters
                for pair in itertools.combinations(cluster, 2)
            }
            client = SavedPairResponses(outcomes, REPEATS, raw_cvs, archive)
            pooled, replayed = rank_candidates(
                job,
                assessments,
                client,
                len(REPEATS),
                {candidate_id: candidate_id for candidate_id in base_scores},
            )
            assert replayed["per_repeat_rankings"] == metrics[role]["per_repeat_rankings"]
            np.testing.assert_allclose(
                [pooled[candidate_id] for candidate_id in base_scores],
                [methods["jev_final"][role][candidate_id] for candidate_id in base_scores],
                rtol=0,
                atol=1e-12,
            )
            cache_counts.update(client.cached)
            scores_by_method = {
                "hard": methods["jev_hard"][role],
                "prob": methods["jev_prob"][role],
                "pooled": pooled,
                "lexical": {
                    candidate_id: sum(
                        mentions(raw_cvs[candidate_id], criterion.label)
                        for criterion in rubric.evaluation_criteria
                    )
                    for candidate_id in base_scores
                },
            }
            # Index zero reproduces the default one-call configuration.
            for repeat_index in REPEATS:
                one_repeat_client = SavedPairResponses(outcomes, (repeat_index,))
                scores_by_method[f"r{repeat_index + 1}"], _ = rank_candidates(
                    job,
                    assessments,
                    one_repeat_client,
                    1,
                    {candidate_id: candidate_id for candidate_id in base_scores},
                )
            candidate_ids = sorted(reference_by_candidate)
            score_arrays = {
                name: np.array(
                    [scores_by_method[name][candidate_id] for candidate_id in candidate_ids]
                )
                for name in METHODS
            }
            reference_scores = np.array(
                [reference_by_candidate[candidate_id] for candidate_id in candidate_ids]
            )
            all_roles[role] = candidate_ids, reference_scores, score_arrays
            discounts = 1 / np.log2(np.arange(2, 7))
            random_ndcg = float(
                reference_scores.mean()
                * discounts.sum()
                / (np.sort(reference_scores)[::-1][:5] @ discounts)
            )
            random_p = 5 / len(candidate_ids)
            top_five = {
                method: set(
                    sorted(
                        candidate_ids,
                        key=lambda candidate_id: (
                            -scores_by_method[method][candidate_id],
                            candidate_id,
                        ),
                    )[:5]
                )
                for method in METHODS
            }
            results = {}
            for name, scores in score_arrays.items():
                results[name] = {
                    metric: METRICS[metric](scores, reference_scores) for metric in METRIC_NAMES
                }
                shortlist_rows.append(
                    [
                        role,
                        name,
                        *[results[name][metric] for metric in METRIC_NAMES],
                        random_ndcg,
                        random_p,
                        5 - len(top_five[name] & top_five["prob"]),
                    ]
                )
            role_report = {
                "clusters": [len(group) for group in clusters],
                "pairs": len(outcomes),
                "unique_cv": len(base_scores),
                "random_ndcg": random_ndcg,
                "random_precision": random_p,
                "scores": results,
                "delta_rho": results["prob"]["spearman"] - results["hard"]["spearman"],
                "top_five_replaced": [
                    5 - len(top_five[method] & top_five["prob"])
                    for method in ("r1", "r2", "r3", "pooled")
                ],
                "repeat_top_five_replaced": [
                    5
                    - len(top_five[f"r{repeat_index + 1}"] & top_five[f"r{other_repeat_index + 1}"])
                    for repeat_index, other_repeat_index in itertools.combinations(REPEATS, 2)
                ],
                "repeat_kendall": [
                    float(
                        kendalltau(
                            [
                                replayed["per_repeat_rankings"][repeat_index].index(candidate_id)
                                for candidate_id in candidate_ids
                            ],
                            [
                                replayed["per_repeat_rankings"][other_repeat_index].index(
                                    candidate_id
                                )
                                for candidate_id in candidate_ids
                            ],
                        ).statistic
                    )
                    for repeat_index, other_repeat_index in itertools.combinations(REPEATS, 2)
                ],
            }
            report["roles"][role] = role_report
            for pair, observations in outcomes.items():
                first, second = pair.split("||")
                reference_difference = (
                    reference_by_candidate[first] - reference_by_candidate[second]
                )
                has_reference_winner = abs(reference_difference) > 1e-12
                if has_reference_winner:
                    jev_delta = scores_by_method["prob"][first] - scores_by_method["prob"][second]
                    if abs(jev_delta) <= 1e-12:
                        matched_rubric["ties"] += 1
                    elif jev_delta * reference_difference > 0:
                        matched_rubric["agree"] += 1
                    else:
                        matched_rubric["disagree"] += 1
                for repeat_index, (winner, probability) in enumerate(observations):
                    shown = client.order[pair, repeat_index]
                    agrees = (
                        (winner == (first if reference_difference > 0 else second))
                        if has_reference_winner
                        else None
                    )
                    records.append(
                        (
                            role,
                            repeat_index + 1,
                            *shown,
                            winner,
                            probability,
                            has_reference_winner,
                            agrees,
                        )
                    )
                for repeat_index, other_repeat_index in itertools.combinations(REPEATS, 2):
                    order = (
                        "same"
                        if client.order[pair, repeat_index]
                        == client.order[pair, other_repeat_index]
                        else "swapped"
                    )
                    order_counts[order + "_n"] += 1
                    order_counts[order + "_agree"] += (
                        observations[repeat_index][0] == observations[other_repeat_index][0]
                    )
            for candidate_id, assessment in saved_assessments.items():
                labels = {
                    evaluation["requirement"]: evaluation["evidence_strength"]
                    for evaluation in baseline[role][candidate_id]["evaluations"]
                }
                for evaluation in assessment["evaluations"]:
                    criterion_records.append(
                        (
                            candidate_id,
                            labels[evaluation["requirement"]],
                            evaluation["evidence_strength"],
                            evaluation["probabilities"],
                            bool(evaluation["evidence"]),
                        )
                    )
                payload = {
                    "model": "deepseek-flash",
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": build_prompt(rubric, raw_cvs[candidate_id])},
                    ],
                }
                for attempt in range(3):
                    salt = "" if attempt == 0 else f"llm-baseline-format-retry-{attempt}"
                    name = f"deepseek/{make_key('deepseek', payload, salt)}.json"
                    if name not in archive.NameToInfo:
                        cache_counts["baseline_archive_missing"] += 1
                        baseline_attempts.append(
                            (role, candidate_id, attempt + 1, "archive_missing")
                        )
                        break
                    try:
                        parsed = parse_answers(json.loads(archive.read(name))["content"], rubric)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        cache_counts["baseline_invalid"] += 1
                        baseline_attempts.append(
                            (role, candidate_id, attempt + 1, "invalid_format")
                        )
                        continue
                    assert parsed == baseline[role][candidate_id]["evaluations"]
                    cache_counts[f"baseline_valid_attempt_{attempt + 1}"] += 1
                    baseline_attempts.append((role, candidate_id, attempt + 1, "valid"))
                    break
            payload = {
                "model": "deepseek-flash",
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _JOB_SYSTEM},
                    {"role": "user", "content": f"Job Posting:\n{postings[role]}"},
                ],
            }
            name = f"deepseek/{make_key('deepseek', payload)}.json"
            if name in archive.NameToInfo:
                cached = json.loads(json.loads(archive.read(name))["content"])[
                    "evaluation_criteria"
                ]
                assert cached == [
                    criterion.model_dump() for criterion in rubric.evaluation_criteria
                ]
                cache_counts["rubric_payload_verified"] += 1

    assert cache_counts["pair_full_vector"] == len(records)
    assert not cache_counts["baseline_archive_missing"]
    assert sum(status == "valid" for _, _, _, status in baseline_attempts) == sum(
        len(scores) for scores in reference.values()
    )
    assert cache_counts["rubric_payload_verified"] == len(reference)
    report["cache"] = dict(cache_counts)
    report["order"] = dict(order_counts)
    report["unique_cv"] = len(
        {
            candidate_id
            for candidate_ids, _, _ in all_roles.values()
            for candidate_id in candidate_ids
        }
    )
    report["mean"] = {
        name: {
            metric: statistics.mean(
                role_result["scores"][name][metric] for role_result in report["roles"].values()
            )
            for metric in METRIC_NAMES
        }
        for name in METHODS
    }
    confusion = Counter(
        (reference_label, predicted_label)
        for _, reference_label, predicted_label, _, _ in criterion_records
    )
    positive = [record for record in criterion_records if record[2] != "none"]
    criterion_probs = np.array(
        [
            label_probabilities[predicted_label]
            for _, _, predicted_label, label_probabilities, _ in criterion_records
        ]
    )
    criterion_matches = np.array(
        [
            reference_label == predicted_label
            for _, reference_label, predicted_label, _, _ in criterion_records
        ]
    )
    report["criterion"] = {
        "confusion": {
            label: [
                confusion[label, predicted_label]
                for predicted_label in ("none", "partial", "strong")
            ]
            for label in ("none", "partial", "strong")
        },
        "positive_with_excerpt": sum(record[-1] for record in positive),
        "positive_total": len(positive),
        "top_probability": float(criterion_probs.mean()),
        "brier": statistics.mean(
            sum(
                (label_probabilities[label] - (label == reference_label)) ** 2
                for label in label_probabilities
            )
            for _, reference_label, _, label_probabilities, _ in criterion_records
        ),
        "ece": sum(
            abs((criterion_probs[bin_members] - criterion_matches[bin_members]).sum())
            for bin_members in np.arange(10)[:, None]
            == np.minimum((criterion_probs * 10).astype(int), 9)
        )
        / len(criterion_records),
    }

    bins = []
    eligible = [row for row in records if row[-2]]
    candidate_indices = {
        candidate_id: position for position, candidate_id in enumerate(sorted(raw_cvs))
    }
    random_generator = np.random.default_rng(0)
    weights = random_generator.multinomial(
        len(raw_cvs), np.full(len(raw_cvs), 1 / len(raw_cvs)), size=4000
    )
    for other_repeat_index in range(5):
        lower_bound, upper_bound = (5 + other_repeat_index) / 10, (6 + other_repeat_index) / 10
        subset = [
            row
            for row in eligible
            if lower_bound <= row[5] and (row[5] < upper_bound or upper_bound == 1)
        ]
        first, second = ([candidate_indices[row[column]] for row in subset] for column in (2, 3))
        pair_weights = weights[:, first] * weights[:, second]
        denominator = pair_weights.sum(axis=1)
        valid = denominator > 0

        def summary(values):
            """Return the average and the range that covers 95% of the samples."""
            intervals = np.percentile(
                (pair_weights[valid] @ values) / denominator[valid], [2.5, 97.5]
            )
            return [float(np.mean(values)), *intervals.tolist()]

        bins.append(
            {
                "lo": lower_bound,
                "hi": upper_bound,
                "n": len(subset),
                "probability": summary([row[5] for row in subset]),
                "agreement": summary([row[-1] for row in subset]),
            }
        )
    report["pairwise"] = {
        "total": len(records),
        "excluded_reference_ties": len(records) - len(eligible),
        "matched_rubric": dict(matched_rubric),
        "bins": bins,
    }

    # A sensitivity analysis for Spearman keeps all appearances of a resampled CV together.
    nested_weights = weights[:1000]
    paired = []
    for cv_counts in nested_weights:
        role_deltas = []
        for candidate_ids, reference_by_candidate, scores in all_roles.values():
            selected = np.repeat(
                np.arange(len(candidate_ids)),
                [cv_counts[candidate_indices[candidate_id]] for candidate_id in candidate_ids],
            )
            probability_correlation = spearman(
                scores["prob"][selected], reference_by_candidate[selected]
            )
            label_correlation = spearman(scores["hard"][selected], reference_by_candidate[selected])
            if np.isfinite(probability_correlation) and np.isfinite(label_correlation):
                role_deltas.append(probability_correlation - label_correlation)
        paired.append(statistics.mean(role_deltas))
    report["cv_bootstrap_rho_delta"] = np.percentile(paired, [2.5, 97.5]).tolist()
    return (
        report,
        shortlist_rows,
        [(*row, "valid_full_vector") for row in records],
        baseline_attempts,
    )


def main():
    """Run the analysis and save its JSON and CSV files."""
    report, shortlist, pairs, baseline_attempts = analysis()
    (OUT / "review_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, header, rows in (
        (
            "review_shortlists.csv",
            ["role", "method", *METRIC_NAMES, "random_ndcg", "random_p", "replaced_from_prob"],
            shortlist,
        ),
        (
            "review_pairs.csv",
            [
                "role",
                "repeat",
                "shown_as_a",
                "shown_as_b",
                "selected",
                "selected_probability",
                "reference_non_tied",
                "agrees_with_reference",
                "response_status",
            ],
            pairs,
        ),
        (
            "review_baseline_attempts.csv",
            ["role", "candidate", "attempt", "response_status"],
            baseline_attempts,
        ),
    ):
        with (OUT / name).open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
