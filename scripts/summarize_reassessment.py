"""Summarize fresh criterion scores on the original rubrics and pools."""

import argparse
import itertools
from pathlib import Path
from statistics import mean

from analyze import jev_methods
from common import ROOT, kendall_tau
from compare_controlled_pairs import journal_summary
from review_protocol import read, write


def top_five(scores):
    """Return the five candidates with the highest scores."""
    return set(sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))[:5])


def summarize(directory):
    """Compare the repeated Jev scores with each other and with the first run."""
    plan = read(directory / "plan.json")
    if plan["scenario"] != "reassess-archived":
        raise ValueError("Expected the frozen-input reassessment scenario.")
    archived, _ = jev_methods(ROOT / "runs/run-t067-r3")
    roles = {}
    for role in plan["roles"]:
        archived_scores = archived["jev_prob"][role]
        runs = [
            read(directory / "roles" / role / f"{index}.json")
            for index in range(plan["order_repeats"])
        ]
        candidate_ids = sorted(archived_scores)
        if any(
            set(run["score"]) != set(candidate_ids) or set(run["assessment"]) != set(candidate_ids)
            for run in runs
        ):
            raise ValueError(f"Assessment pool differs from the archive for {role}.")
        run_comparisons = []
        for first_run, second_run in itertools.combinations(runs, 2):
            first_answers, second_answers = first_run["assessment"], second_run["assessment"]
            if any(
                first_answers[candidate_id].keys() != second_answers[candidate_id].keys()
                for candidate_id in candidate_ids
            ):
                raise ValueError(f"Criterion keys differ for {role}.")
            label_pairs = [
                (answer["label"], second_answers[candidate_id][key]["label"])
                for candidate_id in candidate_ids
                for key, answer in first_answers[candidate_id].items()
            ]
            run_comparisons.append(
                {
                    "kendall_tau_b": kendall_tau(
                        [first_run["score"][candidate_id] for candidate_id in candidate_ids],
                        [second_run["score"][candidate_id] for candidate_id in candidate_ids],
                    ),
                    "new_top_five_members": len(
                        top_five(second_run["score"]) - top_five(first_run["score"])
                    ),
                    "criterion_matches": sum(
                        first_label == second_label for first_label, second_label in label_pairs
                    ),
                    "criterion_comparisons": len(label_pairs),
                }
            )
        roles[role] = {
            "cvs": len(candidate_ids),
            "between_fresh_runs": run_comparisons,
            "new_top_five_members_vs_archive": [
                len(top_five(run["score"]) - top_five(archived_scores)) for run in runs
            ],
        }
    comparisons = [row for role in roles.values() for row in role["between_fresh_runs"]]
    return {
        "plan": plan,
        "roles": roles,
        "journal": journal_summary(directory),
        "mean_kendall_tau_b": mean(row["kendall_tau_b"] for row in comparisons),
        "criterion_matches": sum(row["criterion_matches"] for row in comparisons),
        "criterion_comparisons": sum(row["criterion_comparisons"] for row in comparisons),
        "roles_with_changed_top_five": sum(
            any(run_pair["new_top_five_members"] for run_pair in role["between_fresh_runs"])
            for role in roles.values()
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write(args.out, summarize(args.run))
