"""Evaluate the reviewer experiments against completed independent annotations."""

import argparse
import itertools
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from review_protocol import read, shortlist_metrics, write


def calibration(items):
    """Check whether the model's confidence matches how people voted."""
    if not items:
        return {"n": 0}
    bins = defaultdict(list)
    brier_scores = []
    log_losses = []
    for prediction, vote_shares in items:
        probabilities, label = prediction["probabilities"], prediction["label"]
        if probabilities.keys() != vote_shares.keys():
            raise ValueError("Prediction and human reference support differ.")
        confidence = probabilities[label]
        bins[min(int(confidence * 10), 9)].append((confidence, vote_shares[label]))
        brier_scores.append(
            sum((value - vote_shares[key]) ** 2 for key, value in probabilities.items())
        )
        log_losses.append(
            -sum(
                weight * math.log(max(probabilities[key], 1e-15))
                for key, weight in vote_shares.items()
            )
        )
    reliability = [
        {
            "lo": bin_index / 10,
            "hi": (bin_index + 1) / 10,
            "n": len(rows),
            "mean_probability": mean(confidence for confidence, _ in rows),
            "mean_human_vote": mean(vote_share for _, vote_share in rows),
        }
        for bin_index, rows in sorted(bins.items())
    ]
    return {
        "n": len(items),
        "brier_to_vote_distribution": mean(brier_scores),
        "log_loss": mean(log_losses),
        "ece_against_vote_share": sum(
            row["n"] * abs(row["mean_probability"] - row["mean_human_vote"]) for row in reliability
        )
        / len(items),
        "bins": reliability,
    }


def evidence_audit(decisions):
    """Count how people rated the excerpts of each role."""
    outcomes = defaultdict(Counter)
    for decision in decisions:
        if decision["kind"] == "excerpt":
            outcomes[decision["role"], decision["position"]][
                decision["reference"] or "unresolved"
            ] += 1
    return {
        f"{role}/{stratum}": dict(counts) for (role, stratum), counts in sorted(outcomes.items())
    }


def gold_index(human):
    """Sort the human answers into priorities, criteria, and pairs."""
    priorities = defaultdict(dict)
    criteria, pairs = {}, {}
    unresolved = Counter()
    for decision in human["decisions"]:
        kind, role = decision["kind"], decision["role"]
        if decision["reference"] is None:
            unresolved[kind] += 1
        if kind == "shortlist":
            priorities[role][decision["candidates"][0]] = decision["reference"]
        elif kind == "criterion":
            criteria[role, decision["candidates"][0], decision["criterion"].casefold()] = decision
        elif kind == "pair":
            pairs[role, tuple(sorted(decision["candidates"]))] = decision
    return priorities, criteria, pairs, unresolved


def pair_calibration(records, human_pairs):
    """Compare the model's pair choices with the human votes."""
    values = []
    for record in records:
        key = record["role"], tuple(sorted(record["pair"]))
        if key not in human_pairs:
            raise ValueError(f"Pair lacks matching human annotations: {key}.")
        human = human_pairs[key]
        left_candidate, right_candidate = human["candidates"]
        orientation = {left_candidate: "left", right_candidate: "right"}
        vote_shares = {
            side: human["vote_distribution"][orientation[record[side]]]
            for side in ("left", "right")
        }
        vote_shares["tie"] = human["vote_distribution"]["tie"]
        values.append((record, vote_shares))
    return calibration(values)


def criterion_calibration(role, rubric, predictions, criteria):
    """Compare the model's skill labels with the human votes."""
    matched, errors = [], []
    for candidate_id, answers in predictions.items():
        for index, criterion in enumerate(rubric):
            reference = criteria.get((role, candidate_id, criterion["label"].casefold()))
            if reference is None:
                continue
            answer = answers[f"criterion_{index}_evidence_strength"]
            matched.append((answer, reference["vote_distribution"]))
            if reference["reference"] is not None:
                errors.append((candidate_id, answer["label"] != reference["reference"]))
    return calibration(matched), errors


def audit_groups(groups, role, errors, scores, pool, minimum=5):
    """Use supplied audited group membership only. Suppress cells with too few distinct CVs."""
    output = {}
    for group in sorted(set(groups.values())):
        members = {candidate_id for candidate_id in scores if groups.get(candidate_id) == group}
        if len(members) < minimum:
            continue
        per_cv = defaultdict(list)
        for candidate_id, error in errors:
            if candidate_id in members:
                per_cv[candidate_id].append(error)
        high_priority_members = {
            candidate_id for candidate_id in members if scores[candidate_id] == 2
        }
        output[f"{role}/{group}"] = {
            "n_cvs": len(members),
            "criterion_error": mean(mean(error_values) for error_values in per_cv.values())
            if len(per_cv) >= minimum
            else None,
            "high_priority_gate_exclusion": len(high_priority_members - pool)
            / len(high_priority_members)
            if len(high_priority_members) >= minimum
            else None,
        }
    return output


def top_five(scores):
    """Return the five candidates with the highest scores."""
    return set(sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))[:5])


def cluster_orders(clusters, scores):
    """Remember who comes first in every pair inside a group of close scores."""
    return {
        (first_candidate, second_candidate): (-scores[first_candidate], first_candidate)
        < (-scores[second_candidate], second_candidate)
        for cluster in clusters
        for first_candidate, second_candidate in itertools.combinations(sorted(cluster), 2)
    }


def cluster_turnover(first, second):
    """Count the pairs that changed order between two runs."""
    common = first.keys() & second.keys()
    return {
        "shared_within_cluster_pairs": len(common),
        "changed_order": sum(first[pair] != second[pair] for pair in common),
    }


def evaluate_paths(experiments, human, demographics):
    """Compare every experiment with the human answers."""
    priorities, criteria, pairs, unresolved = gold_index(human)
    results = {
        "human_agreement": human["agreement"],
        "unresolved": dict(unresolved),
        "excerpt_audit": evidence_audit(human["decisions"]),
        "experiments": {},
        "fixed_vs_refreshed": {},
    }
    all_shortlists = {}
    for experiment_folder in experiments:
        plan = read(experiment_folder / "plan.json")
        if plan["dataset_digest"] != human["input_digest"]:
            raise ValueError(
                f"{experiment_folder.name}: annotations and experiment use different postings or CVs."
            )
        if experiment_folder.name in results["experiments"]:
            raise ValueError(f"Duplicate experiment directory name: {experiment_folder.name}")
        experiment = {"plan": plan, "roles": {}, "turnover": {}, "groups": {}, "request_counts": []}
        if plan["scenario"] == "pair":
            if not (experiment_folder / "pairs.json").exists():
                raise ValueError(
                    f"{experiment_folder.name}: finish all planned pair requests before evaluation."
                )
            pair_result = read(experiment_folder / "pairs.json")
            experiment["paired_reliability"] = pair_result["repeatability"]
            experiment["paired_calibration"] = pair_calibration(pair_result["records"], pairs)
        repeated = defaultdict(dict)
        cluster_repeats = defaultdict(dict)
        role_paths = sorted((experiment_folder / "roles").glob("*/*.json"))
        if (
            plan["scenario"] != "pair"
            and len(role_paths) != len(plan["roles"]) * plan["order_repeats"]
        ):
            raise ValueError(
                f"{experiment_folder.name}: finish all planned role repeats before evaluation."
            )
        for path in role_paths:
            role, repeat = path.parent.name, path.stem
            saved_result = read(path)
            role_priorities = priorities[role]
            if not role_priorities or any(value is None for value in role_priorities.values()):
                raise ValueError(
                    f"{role}: complete or independently adjudicate all shortlist votes."
                )
            human_scores = {
                candidate_id: int(priority) for candidate_id, priority in role_priorities.items()
            }
            same_rubric = saved_result["rubric"] == human["checked_rubric"].get(role, [])
            calibration_summary, errors = (
                criterion_calibration(
                    role, saved_result["rubric"], saved_result["assessment"], criteria
                )
                if same_rubric
                else ({"n": 0, "status": "rubric_changed"}, [])
            )
            role_stats = {"criterion_calibration": calibration_summary, "thresholds": {}}
            comparators = saved_result["comparators"]
            if comparators.get("autoregressive_probabilities"):
                role_stats["autoregressive_calibration"], _ = criterion_calibration(
                    role,
                    saved_result["rubric"],
                    comparators["autoregressive_probabilities"],
                    criteria,
                )
            label_weights = {"none": 0.0, "partial": 0.5, "strong": 1.0}
            hard_scores = {
                candidate_id: mean(label_weights[answer["label"]] for answer in record.values())
                for candidate_id, record in saved_result["assessment"].items()
            }
            for threshold, pool_members in saved_result["pools"].items():
                rankings = {
                    "probability": saved_result["score"],
                    "hard": hard_scores,
                    "tournament": saved_result["tournament"][threshold],
                }
                for method in ("autoregressive", "lexical"):
                    if method in comparators:
                        rankings[method] = comparators[method]
                if threshold in comparators.get("listwise_by_threshold", {}):
                    rankings["listwise"] = comparators["listwise_by_threshold"][threshold][
                        "relevance"
                    ]
                scores_by_method = {
                    method: {candidate_id: ranking[candidate_id] for candidate_id in pool_members}
                    for method, ranking in rankings.items()
                }
                role_stats["thresholds"][threshold] = {
                    method: shortlist_metrics(scores, human_scores, pool_members)
                    for method, scores in scores_by_method.items()
                }
                top_five_by_method = {
                    method: top_five(scores) for method, scores in scores_by_method.items()
                }
                repeated[role, threshold][repeat] = top_five_by_method
                cluster_repeats[role, threshold][repeat] = cluster_orders(
                    saved_result["clusters"][threshold], saved_result["tournament"][threshold]
                )
                if demographics:
                    experiment["groups"].update(
                        {
                            f"{repeat}/{threshold}/{group}": value
                            for group, value in audit_groups(
                                demographics, role, errors, human_scores, set(pool_members)
                            ).items()
                        }
                    )
            experiment["roles"][role + "/" + repeat] = role_stats
        for (role, threshold), repeats in repeated.items():
            orders_by_repeat = cluster_repeats[role, threshold]
            experiment["turnover"][f"{role}/{threshold}"] = [
                {
                    "repeats": [first_repeat, second_repeat],
                    "entered": {
                        method: len(repeats[second_repeat][method] - shortlist)
                        for method, shortlist in repeats[first_repeat].items()
                    },
                    "left": {
                        method: len(shortlist - repeats[second_repeat][method])
                        for method, shortlist in repeats[first_repeat].items()
                    },
                    "tournament_within_clusters": cluster_turnover(
                        orders_by_repeat[first_repeat], orders_by_repeat[second_repeat]
                    ),
                }
                for first_repeat, second_repeat in itertools.combinations(repeats, 2)
            ]
        all_shortlists[experiment_folder.name] = repeated
        with sqlite3.connect(
            (experiment_folder / "requests.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        ) as database:
            experiment["request_counts"] = [
                dict(zip(("provider", "requested_model", "resolved_model", "status", "n"), row))
                for row in database.execute(
                    "SELECT provider,requested_model,resolved_model,status,COUNT(*) "
                    "FROM attempts GROUP BY 1,2,3,4"
                )
            ]
        results["experiments"][experiment_folder.name] = experiment
    fixed = [
        name
        for name, experiment in results["experiments"].items()
        if experiment["plan"]["scenario"] == "fixed"
    ]
    refreshed = [
        name
        for name, experiment in results["experiments"].items()
        if experiment["plan"]["scenario"] == "refreshed"
    ]
    for first, second in itertools.product(fixed, refreshed):
        original, fresh = all_shortlists[first], all_shortlists[second]
        results["fixed_vs_refreshed"][f"{first}/{second}"] = {
            f"{role}/{threshold}": [
                {
                    "repeat": repeat,
                    "entered": {
                        method: len(fresh[key][repeat][method] - earlier_top_five)
                        for method, earlier_top_five in earlier_top_fives.items()
                    },
                    "left": {
                        method: len(earlier_top_five - fresh[key][repeat][method])
                        for method, earlier_top_five in earlier_top_fives.items()
                    },
                }
                for repeat, earlier_top_fives in original[key].items()
                if repeat in fresh[key]
            ]
            for key in sorted(original.keys() & fresh.keys())
            for role, threshold in [key]
        }
    return results


def main():
    """Read the files and save the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, nargs="+", required=True)
    parser.add_argument("--verified-groups", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    demographics = read(args.verified_groups) if args.verified_groups else {}
    report = evaluate_paths(args.experiments, read(args.human), demographics)
    write(args.out, report)


if __name__ == "__main__":
    main()
