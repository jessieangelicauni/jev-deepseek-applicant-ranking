"""Replay a shortlist-review rule on the pseudonymized Jev/DeepSeek runs."""

import argparse
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


REPLAY = (
    Path(__file__).resolve().parents[1]
    / "results/reviewer_protocol/model_comparison_replay.json.gz"
)
TOP_K = 5
BUDGETS = (2, 4, 6)


def expected(label_probabilities):
    """Turn label chances into one score: partial counts half and strong counts full."""
    _, partial, strong = label_probabilities
    return 0.5 * partial + strong


def ordered(scores):
    """Order candidates from the highest score to the lowest."""
    # Ignore numerical noise when two sums represent the same score.
    return sorted(scores, key=lambda candidate_id: (-round(scores[candidate_id], 12), candidate_id))


def analyze_role(observations):
    """Find the candidates whose place in the top five is not certain."""
    pool_rows = {
        candidate_id: row for candidate_id, row in observations.items() if "0.67" in row["gates"]
    }
    criterion_scores = {
        candidate_id: [
            expected(label_probabilities)
            for label_probabilities in row["runs"][0]["jev_probabilities"]
        ]
        for candidate_id, row in pool_rows.items()
    }
    total_scores = {
        candidate_id: math.fsum(values) for candidate_id, values in criterion_scores.items()
    }
    ranked_candidates = ordered(total_scores)
    shortlist = set(ranked_candidates[:TOP_K])
    midpoint = mean(
        total_scores[candidate_id] for candidate_id in ranked_candidates[TOP_K - 1 : TOP_K + 1]
    )
    distances = {
        candidate_id: abs(total - midpoint) for candidate_id, total in total_scores.items()
    }
    criteria_that_change_top_five = {candidate_id: [] for candidate_id in ranked_candidates}
    for criterion in range(len(criterion_scores[ranked_candidates[0]])):
        changed_totals = {
            candidate_id: total_scores[candidate_id] - criterion_scores[candidate_id][criterion]
            for candidate_id in ranked_candidates
        }
        changed = shortlist.symmetric_difference(ordered(changed_totals)[:TOP_K])
        for candidate_id in changed:
            criteria_that_change_top_five[candidate_id].append(criterion + 1)

    reviewers = {
        "criterion_deletion": sorted(
            ranked_candidates,
            key=lambda candidate_id: (
                -len(criteria_that_change_top_five[candidate_id]),
                round(distances[candidate_id], 12),
                candidate_id,
            ),
        ),
        "score_margin": sorted(
            ranked_candidates,
            key=lambda candidate_id: (round(distances[candidate_id], 12), candidate_id),
        ),
    }
    targets = {}
    for model in ("jev", "deepseek"):
        scores = {
            candidate_id: math.fsum(
                expected(label_probabilities)
                for label_probabilities in row["runs"][1][f"{model}_probabilities"]
            )
            for candidate_id, row in pool_rows.items()
        }
        targets[model] = shortlist.symmetric_difference(ordered(scores)[:TOP_K])
    return {
        "shortlist": ranked_candidates[:TOP_K],
        "switched_on_omission": criteria_that_change_top_five,
        "priority": reviewers,
        "repeat_disagreement": {
            model: sorted(candidate_ids) for model, candidate_ids in targets.items()
        },
    }


def weighted_kappa(matrix):
    """Measure label agreement. Labels that are close count as a smaller mistake."""
    total = sum(map(sum, matrix))
    row_totals = list(map(sum, matrix))
    column_totals = list(map(sum, zip(*matrix, strict=True)))
    observed_distance = sum(
        abs(row_index - column_index) * count
        for row_index, row in enumerate(matrix)
        for column_index, count in enumerate(row)
    )
    expected_distance = sum(
        abs(row_index - column_index) * row_total * column_total / total
        for row_index, row_total in enumerate(row_totals)
        for column_index, column_total in enumerate(column_totals)
    )
    return 1 - observed_distance / expected_distance


def evaluate(replay):
    """Count how many uncertain candidates each review order finds."""
    roles = {role: analyze_role(row["observations"]) for role, row in replay["roles"].items()}
    matrix = [[0] * 3 for _ in range(3)]
    for role in replay["roles"].values():
        for row in role["observations"].values():
            if "0.67" in row["gates"]:
                for run in row["runs"]:
                    for jev_label, deepseek_label in zip(
                        run["jev_labels"], run["deepseek_labels"], strict=True
                    ):
                        matrix[jev_label][deepseek_label] += 1

    results = {}
    for model in ("jev", "deepseek"):
        disagreements = sum(len(row["repeat_disagreement"][model]) for row in roles.values())
        results[model] = {"disagreements": disagreements, "budgets": {}}
        for budget in BUDGETS:
            counts_by_candidate = defaultdict(Counter)
            random_hits = 0.0
            reviewed = 0
            for row in roles.values():
                target = row["repeat_disagreement"][model]
                pool_size = len(row["switched_on_omission"])
                reviewed += min(budget, pool_size)
                random_hits += len(target) * min(budget, pool_size) / pool_size
                for candidate_id in target:
                    counts_by_candidate[candidate_id]["target"] += 1
                    for method, priority in row["priority"].items():
                        counts_by_candidate[candidate_id][method] += (
                            candidate_id in priority[:budget]
                        )
            hit_counts = {
                method: sum(record[method] for record in counts_by_candidate.values())
                for method in ("criterion_deletion", "score_margin")
            }
            results[model]["budgets"][budget] = {
                "reviewed": reviewed,
                "hits": hit_counts,
                "random_expected_hits": random_hits,
            }
            if model == "deepseek" and budget == 4:
                population = [
                    counts_by_candidate[candidate_id]
                    for candidate_id in replay["cv_resampling_order"]
                ]
                random_generator = random.Random(20261218)
                differences = []
                for _ in range(5000):
                    sampled_counts = random_generator.choices(population, k=len(population))
                    count = sum(row["target"] for row in sampled_counts)
                    if count:
                        differences.append(
                            sum(
                                row["criterion_deletion"] - row["score_margin"]
                                for row in sampled_counts
                            )
                            / count
                        )
                differences.sort()
                results[model]["budgets"][budget]["capture_difference_ci"] = [
                    differences[int(quantile * (len(differences) - 1))]
                    for quantile in (0.025, 0.975)
                ]
    return {
        "top_k": TOP_K,
        "ordinal_confusion": matrix,
        "linear_weighted_kappa": weighted_kappa(matrix),
        "observations": sum(len(row["switched_on_omission"]) for row in roles.values()),
        "targets": results,
        "roles": roles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the full replay, including candidate-level review reasons.",
    )
    args = parser.parse_args()
    with gzip.open(REPLAY, "rt", encoding="utf-8") as handle:
        result = evaluate(json.load(handle))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "roles"}, indent=2))
