"""Compare the two balanced archived-rubric pilot arms against the saved DeepSeek ordering."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from analyze import read_scores_csv
from common import ROOT
from review_protocol import read, write
from run_review_experiments import pair_reliability


def pair_key(record):
    """Name one comparison by its role, pair, order, and repeat."""
    return record["role"], tuple(record["pair"]), record["order"], record["repeat"]


def matches(record, reference_winner):
    """Return 1 when the chosen CV is the reference winner, otherwise 0."""
    if record["label"] == "tie":
        return 0
    return int(record[record["label"]] == reference_winner)


def summarize_arm(records):
    """Count how often one experiment agrees with the reference."""
    selected_probabilities = [record["probabilities"][record["label"]] for record, _ in records]
    match_values = [matches(record, reference_winner) for record, reference_winner in records]
    return {
        "n": len(records),
        "agreement": mean(match_values),
        "mean_selected_probability": mean(selected_probabilities),
        "model_tie_responses": sum(record["label"] == "tie" for record, _ in records),
    }


def paired_ci(differences):
    """Resample the CVs many times to find a 95% range for the average difference."""
    candidate_positions = {
        candidate_id: position
        for position, candidate_id in enumerate(
            sorted({candidate_id for _, pair in differences for candidate_id in pair})
        )
    }
    weights = np.random.default_rng(2026).multinomial(
        len(candidate_positions),
        np.full(len(candidate_positions), 1 / len(candidate_positions)),
        size=4000,
    )
    first_positions, second_positions = (
        [candidate_positions[pair[side]] for _, pair in sorted(differences)] for side in (0, 1)
    )
    pair_weights = weights[:, first_positions] * weights[:, second_positions]
    totals = pair_weights.sum(axis=1)
    valid = totals > 0
    values = np.array([mean(differences[key]) for key in sorted(differences)])
    sampled_averages = (pair_weights[valid] @ values) / totals[valid]
    return np.percentile(sampled_averages, [2.5, 97.5]).tolist()


def compare(overall, rubric, reference):
    """Compare the two question styles on the same CV pairs."""
    records_by_arm = [
        {pair_key(row): row for row in arm_records} for arm_records in (overall, rubric)
    ]
    if (
        records_by_arm[0].keys() != records_by_arm[1].keys()
        or len(records_by_arm[0]) != len(overall)
        or len(records_by_arm[1]) != len(rubric)
    ):
        raise ValueError("Pilot arms must cover the same pair, order, and repeat keys once.")
    compared_records = ([], [])
    tied_pairs = set()
    differences = defaultdict(list)
    rubric_ties = 0
    for key in sorted(records_by_arm[0]):
        role, pair, _, _ = key
        first_candidate, second_candidate = pair
        overall_record, rubric_record = records_by_arm[0][key], records_by_arm[1][key]
        if (overall_record["left"], overall_record["right"]) != (
            rubric_record["left"],
            rubric_record["right"],
        ):
            raise ValueError("Pairs were not presented in matching orders.")
        if math.isclose(
            reference[role][first_candidate],
            reference[role][second_candidate],
            rel_tol=0,
            abs_tol=1e-12,
        ):
            tied_pairs.add((role, pair))
            rubric_ties += rubric_record["label"] == "tie"
            continue
        winner = (
            first_candidate
            if reference[role][first_candidate] > reference[role][second_candidate]
            else second_candidate
        )
        compared_records[0].append((overall_record, winner))
        compared_records[1].append((rubric_record, winner))
        differences[role, pair].append(
            matches(rubric_record, winner) - matches(overall_record, winner)
        )
    if not differences:
        raise ValueError("No non-tied DeepSeek comparisons.")
    return {
        "pairs": len(differences) + len(tied_pairs),
        "reference_tied_pairs": len(tied_pairs),
        "rubric_tie_responses_on_reference_ties": rubric_ties,
        "overall": summarize_arm(compared_records[0]),
        "rubric": summarize_arm(compared_records[1]),
        "rubric_minus_overall_agreement": mean(
            mean(pair_differences) for pair_differences in differences.values()
        ),
        "rubric_minus_overall_cv_bootstrap_ci95": paired_ci(differences),
    }


def journal_summary(directory):
    """Count the requests and tokens saved in a request journal."""
    path = (directory / "requests.sqlite3").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as database:
        counts = [
            dict(zip(("model", "status", "count"), row))
            for row in database.execute(
                "SELECT resolved_model,status,COUNT(*) FROM attempts GROUP BY 1,2"
            )
        ]
        window = list(
            database.execute("SELECT MIN(recorded_at), MAX(recorded_at) FROM attempts").fetchone()
        )
        usage = [
            json.loads(value)
            for (value,) in database.execute("SELECT usage FROM attempts WHERE status='ok'")
        ]
    return {
        "attempts_by_status": counts,
        "utc_window": window,
        "reported_input_tokens": sum(
            int(row.get("input_tokens", row.get("prompt_tokens", 0)) or 0)
            for row in (usage_record or {} for usage_record in usage)
        ),
        "reported_output_tokens": sum(
            int(row.get("output_tokens", row.get("completion_tokens", 0)) or 0)
            for row in (usage_record or {} for usage_record in usage)
        ),
    }


def direct_reference_summary(jev_records, reference):
    """Compare Jev's choices with DeepSeek's choices on the same pairs."""

    def key(row):
        """Name one comparison by its role, pair, and order."""
        return row["role"], tuple(row["pair"]), row["order"]

    reference_by_key = {key(row): row for row in reference}
    if len(reference_by_key) != len(reference) or reference_by_key.keys() != {
        key(row) for row in jev_records
    }:
        raise ValueError("Direct reference does not match the Jev presentation orders.")
    match_values, brier_scores, selected_probabilities = [], [], []
    reference_winners = defaultdict(set)
    agreement_by_pair = defaultdict(list)
    for row in jev_records:
        reference_row = reference_by_key[key(row)]
        if (reference_row["left"], reference_row["right"]) != (row["left"], row["right"]):
            raise ValueError("Direct reference was presented in a different order.")
        label = reference_row["label"]
        reference_winners[key(row)[:2]].add(label if label == "tie" else reference_row[label])
        is_match = row["label"] == label
        match_values.append(is_match)
        agreement_by_pair[key(row)[:2]].append(float(is_match))
        brier_scores.append(
            sum(
                (probability - (option == label)) ** 2
                for option, probability in row["probabilities"].items()
            )
        )
        selected_probabilities.append(row["probabilities"][row["label"]])
    return {
        "reference_requests": len(reference_by_key),
        "jev_responses": len(jev_records),
        "agreement_count": sum(match_values),
        "agreement": mean(match_values),
        "agreement_cv_bootstrap_ci95": paired_ci(agreement_by_pair),
        "mean_selected_probability": mean(selected_probabilities),
        "brier": mean(brier_scores),
        "deepseek_tie_responses": sum(row["label"] == "tie" for row in reference),
        "pairs_with_reference_order_disagreement": sum(
            len(winners) > 1 for winners in reference_winners.values()
        ),
    }


def main():
    """Read both experiments and save the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overall", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--direct-reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arm_folders = {"overall": args.overall, "rubric": args.rubric}
    results = {key: read(path / "pairs.json") for key, path in arm_folders.items()}
    plans = {key: read(path / "plan.json") for key, path in arm_folders.items()}
    for name, plan in plans.items():
        assert plan["scenario"] == f"pair-archived-{name}"
        assert len(results[name]["records"]) == plan["controlled_pairs"] * 2 * plan["order_repeats"]
    assert plans["overall"]["input_digest"] == plans["rubric"]["input_digest"]
    reference = read_scores_csv(ROOT / "results/llm_baseline_t067/llm_baseline.csv")
    summary = compare(results["overall"]["records"], results["rubric"]["records"], reference)
    summary["repeatability"] = {
        key: pair_reliability(output["records"]) for key, output in results.items()
    }
    summary["journal"] = {key: journal_summary(path) for key, path in arm_folders.items()}
    summary["plans"] = plans
    if args.direct_reference:
        path = args.direct_reference
        plan = read(path / "plan.json")
        if plan["pilot_digest"] != plans["rubric"]["input_digest"]:
            raise ValueError("Direct model reference was collected for a different pilot.")
        summary["direct_reference"] = direct_reference_summary(
            results["rubric"]["records"], read(path / "reference.json")
        )
        summary["direct_reference"]["journal"] = journal_summary(path)
    write(args.out, summary)


if __name__ == "__main__":
    main()
