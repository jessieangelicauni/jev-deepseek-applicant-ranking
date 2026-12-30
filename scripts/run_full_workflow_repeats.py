"""Repeat rubric extraction, gating, and ranking across all archived roles."""

import argparse
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from dotenv import dotenv_values

from common import ROOT, kendall_tau
from assessment import make_questions
from compare_controlled_pairs import journal_summary
from embedding import embed_phrases, phrases
from evaluate_shortlist_boundary import CAP, adjust, ranking, select_pairs
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from ranking import pair_order, pair_request
from review_protocol import identifier, read, write
from run_full_model_comparison import GATE, MODEL
from run_local_review_pilot import original_rubric
from run_review_experiments import (
    RequestJournal,
    aggregate_scores,
    gate_scores,
    pools_at_thresholds,
)

RUNS = ROOT / "results/reviewer_runs"
DESTINATION = RUNS / "full_workflow_repeats"
REPORT = ROOT / "results/reviewer_protocol/full_workflow_repeats.json"
THRESHOLD = 0.67


def compare_runs(first_run, second_run):
    """Compare two runs: who was included, who is in the top five, and in what order."""
    first_pool, second_pool = set(first_run["base"]), set(second_run["base"])
    common = sorted(first_pool & second_pool)
    first_ranks, second_ranks = (
        {candidate_id: position for position, candidate_id in enumerate(ranking(run["adjusted"]))}
        for run in (first_run, second_run)
    )
    rank_agreement = kendall_tau(
        [first_ranks[candidate_id] for candidate_id in common],
        [second_ranks[candidate_id] for candidate_id in common],
    )
    eligible = [
        {
            tuple(sorted(pair))
            for cluster in run["clusters"]
            for pair in itertools.combinations(cluster, 2)
        }
        for run in (first_run, second_run)
    ]
    shared_pairs = eligible[0] & eligible[1]
    return {
        "pool_overlap": len(common),
        "pool_jaccard": len(common) / len(first_pool | second_pool)
        if first_pool | second_pool
        else None,
        "top_five_overlap_base": len(
            set(ranking(first_run["base"])[:5]) & set(ranking(second_run["base"])[:5])
        ),
        "top_five_overlap_final": len(
            set(ranking(first_run["adjusted"])[:5]) & set(ranking(second_run["adjusted"])[:5])
        ),
        "shared_within_cluster_pairs": len(shared_pairs),
        "shared_within_cluster_order_reversals": sum(
            (first_ranks[first_candidate] < first_ranks[second_candidate])
            != (second_ranks[first_candidate] < second_ranks[second_candidate])
            for first_candidate, second_candidate in shared_pairs
        ),
        "common_pool_kendall_tau_b": None if rank_agreement != rank_agreement else rank_agreement,
    }


def replay_records(runs):
    """Copy the runs with made-up CV names."""
    candidate_ids = sorted(
        {
            candidate_id
            for records in runs.values()
            for record in records
            for candidate_id in record["base"]
        }
    )
    # Preserve the applicant-ID tie order and redact repository IDs.
    aliases = {
        candidate_id: f"study-{number:03d}" for number, candidate_id in enumerate(candidate_ids, 1)
    }
    return {
        kind: [
            {
                "base": {
                    aliases[candidate_id]: value for candidate_id, value in row["base"].items()
                },
                "adjusted": {
                    aliases[candidate_id]: value for candidate_id, value in row["adjusted"].items()
                },
                "clusters": [
                    [aliases[candidate_id] for candidate_id in cluster]
                    for cluster in row["clusters"]
                ],
                "criteria": row["criteria"],
                "pair_calls": row["pair_calls"],
            }
            for row in records
        ]
        for kind, records in runs.items()
    }


def run_role(role, cv_texts, archived_gate, keys, revision, budget):
    """Run one role twice with the saved rubric and twice with new rubrics."""
    job = load_cached_rubric(role)
    output_folder = DESTINATION / role
    plan = {
        "role": role,
        "digest": identifier(cv_texts, job.model_dump(), sorted(archived_gate)),
        "encoder_revision": revision,
        "threshold": THRESHOLD,
        "pair_cap": CAP,
    }
    path = output_folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Workflow inputs changed for {role}.")
    write(path, plan)
    journal = RequestJournal(output_folder, MODEL, budget, keys)
    runs = {"fixed": [], "refreshed": []}
    try:
        fixed_pool = pools_at_thresholds(gate_scores(job, cv_texts), [THRESHOLD])[str(THRESHOLD)]
        if set(fixed_pool) != set(archived_gate):
            raise ValueError(f"The encoder did not reproduce the original pool for {role}.")
        for repeat in range(2):
            for kind, records in runs.items():
                checkpoint = output_folder / f"{kind}-{repeat}.json"
                if checkpoint.exists():
                    records.append(read(checkpoint))
                    continue
                active_job = job
                if kind == "fixed":
                    base_scores = read(
                        RUNS / "fresh_assessment" / "roles" / role / f"{repeat}.json"
                    )["score"]
                    if set(base_scores) != set(fixed_pool):
                        raise ValueError(
                            f"Fixed assessments differ from the reproduced gate for {role}."
                        )
                else:
                    active_job = job.model_copy(
                        update={"evaluation_criteria": original_rubric(journal, job, repeat)}
                    )
                    pool = pools_at_thresholds(gate_scores(active_job, cv_texts), [THRESHOLD])[
                        str(THRESHOLD)
                    ]
                    questions = make_questions(active_job)
                    answers = {
                        candidate_id: journal.jev(
                            cv_texts[candidate_id],
                            questions,
                            ("full-refresh-assess", role, repeat, candidate_id),
                        )
                        for candidate_id in pool
                    }
                    base_scores = aggregate_scores(answers)
                clusters, policies = select_pairs(base_scores, {}, role, policies=("margin",))
                pairs = policies["margin"]
                probabilities = {}
                for pair in pairs:
                    left, right = pair_order(role, pair, repeat)
                    state, question = pair_request(active_job, cv_texts[left], cv_texts[right])
                    result = journal.jev(
                        state, [question], ("full-refresh-pair", kind, role, repeat, left, right)
                    )
                    probabilities[pair] = result[question.key]["probabilities"][
                        "A" if left == pair[0] else "B"
                    ]
                record = {
                    "base": base_scores,
                    "adjusted": adjust(base_scores, clusters, pairs, probabilities),
                    "clusters": clusters,
                    "pair_calls": len(pairs),
                    "criteria": [criterion.label for criterion in active_job.evaluation_criteria],
                }
                write(checkpoint, record)
                records.append(record)
        print(
            f"{role}: regenerated pool sizes {[len(record['base']) for record in runs['refreshed']]}",
            flush=True,
        )
    finally:
        journal.close()
    return role, {
        **{
            kind: {
                **compare_runs(*records),
                "pool_sizes": [len(record["base"]) for record in records],
                "pair_calls": sum(record["pair_calls"] for record in records),
            }
            for kind, records in runs.items()
        },
        "fixed_vs_refreshed": [
            compare_runs(fixed_run, refreshed_run)
            for fixed_run, refreshed_run in zip(runs["fixed"], runs["refreshed"], strict=True)
        ],
        "request_journal": journal_summary(output_folder),
        "replay": replay_records(runs),
    }


def main():
    """Run all roles and save the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--request-budget-per-role", type=int, default=260)
    args = parser.parse_args()
    if min(args.workers, args.request_budget_per_role) < 1:
        parser.error("Workers and budget must be positive.")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        provider: config.get(f"CANDIDATE_RANKING_{provider.upper()}_API_KEY")
        for provider in ("jev", "deepseek")
    }
    if not all(keys.values()):
        raise ValueError("Both API credentials are required.")
    gate_sweep = read(GATE)
    revision = gate_sweep["encoder_revision"]
    os.environ["CANDIDATE_RANKING_NOMIC_REVISION"] = revision
    cv_texts = {cv_text.id: cv_text.raw_text for cv_text in load_candidates(ROOT / "cv")}
    embed_phrases(sorted(set().union(*(phrases(candidate) for candidate in cv_texts.values()))))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = [
            executor.submit(
                run_role,
                role,
                cv_texts,
                row["thresholds"][str(THRESHOLD)]["pool"],
                keys,
                revision,
                args.request_budget_per_role,
            )
            for role, row in gate_sweep["roles"].items()
        ]
        roles = dict(task.result() for task in tasks)
    summary = {
        kind: {
            "total_observations": sum(sum(row[kind]["pool_sizes"]) for row in roles.values()),
            "mean_pool_jaccard": mean(
                row[kind]["pool_jaccard"]
                for row in roles.values()
                if row[kind]["pool_jaccard"] is not None
            ),
            "roles_with_changed_top_five": sum(
                row[kind]["top_five_overlap_final"] < min(5, max(row[kind]["pool_sizes"]))
                for row in roles.values()
            ),
            "shared_within_cluster_pairs": sum(
                row[kind]["shared_within_cluster_pairs"] for row in roles.values()
            ),
            "shared_within_cluster_order_reversals": sum(
                row[kind]["shared_within_cluster_order_reversals"] for row in roles.values()
            ),
            "pair_calls": sum(row[kind]["pair_calls"] for row in roles.values()),
        }
        for kind in ("fixed", "refreshed")
    }
    write(REPORT, {"threshold": THRESHOLD, "pair_cap": CAP, "roles": roles, "summary": summary})


if __name__ == "__main__":
    main()
