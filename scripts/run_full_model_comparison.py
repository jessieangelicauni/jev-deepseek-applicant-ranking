"""Collect repeated DeepSeek assessments and listwise rankings on the ten Jev pools."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

from dotenv import dotenv_values

from analyze import read_scores_csv
from assessment import make_questions
from common import ROOT
from compare_controlled_pairs import journal_summary
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from review_protocol import identifier, read, write
from run_local_review_pilot import criterion_baseline
from run_review_experiments import RequestJournal, listwise

LIVE = ROOT / "results/reviewer_runs/full_model_comparison"
REFERENCE = ROOT / "results/llm_baseline_t067"
GATE = ROOT / "results/reviewer_protocol/gate_sweep.json"
MODEL = "deepseek-flash"
REPEATS = 2


def collect_role(job, cv_texts, api_key, budget):
    """Ask DeepSeek to score one role twice and rank its candidates."""
    role = job.id
    directory = LIVE / role
    rubric = [criterion.model_dump() for criterion in job.evaluation_criteria]
    plan = {
        "role": role,
        "pool": len(cv_texts),
        "model": MODEL,
        "temperature": 0,
        "repeats": REPEATS,
        "digest": identifier(cv_texts, job.model_dump()),
    }
    path = directory / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Experiment inputs for {role} do not match the saved plan.")
    write(path, plan)
    journal = RequestJournal(directory, MODEL, budget, {"deepseek": api_key})
    try:
        for repeat in range(REPEATS):
            result_path = directory / f"assessment_{repeat}.json"
            if not result_path.exists():
                answers = {
                    candidate_id: criterion_baseline(
                        journal, role, rubric, cv_text, (repeat, candidate_id)
                    )
                    for candidate_id, cv_text in cv_texts.items()
                }
                write(result_path, answers)
        result_path = directory / "listwise.json"
        if not result_path.exists():
            write(result_path, listwise(journal, job, cv_texts, ("all-roles-listwise", role)))
    finally:
        journal.close()
    print(f"{role}: {len(cv_texts)} CVs, both repeats and listwise ranking complete.", flush=True)
    return role, journal_summary(directory)


def collect_gate_role(job, cv_texts, keys, budget):
    """Ask both models to score the extra CVs that a looser filter lets in."""
    directory = LIVE / job.id / "gate_expansion"
    rubric = [criterion.model_dump() for criterion in job.evaluation_criteria]
    questions = make_questions(job)
    plan = {
        "role": job.id,
        "pool": len(cv_texts),
        "model": MODEL,
        "threshold": 0.64,
        "digest": identifier(cv_texts, job.model_dump()),
    }
    path = directory / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Expanded pool for {job.id} does not match the saved plan.")
    write(path, plan)
    journal = RequestJournal(directory, MODEL, budget, keys)
    try:
        result_path = directory / "assessments.json"
        if not result_path.exists():
            answers = {}
            for candidate_id, cv_text in cv_texts.items():
                answers[candidate_id] = {
                    "jev": journal.jev(
                        cv_text, questions, ("gate-expansion", job.id, candidate_id)
                    ),
                    "deepseek": criterion_baseline(
                        journal, job.id, rubric, cv_text, ("gate-expansion", candidate_id)
                    ),
                }
            write(result_path, answers)
    finally:
        journal.close()
    print(f"{job.id}: {len(cv_texts)} additional CVs assessed by both models.", flush=True)


def main():
    """Read the options and collect answers for all roles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--request-budget-per-role", type=int, default=180)
    parser.add_argument("--gate-expansion", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.request_budget_per_role) < 1:
        parser.error("Workers and per-role request budget must be positive.")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        name: config.get(f"CANDIDATE_RANKING_{name.upper()}_API_KEY")
        for name in ("deepseek", "jev")
    }
    if not keys["deepseek"] or (args.gate_expansion and not keys["jev"]):
        raise ValueError("The required model API credentials are missing.")
    cv_texts = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    pools = read_scores_csv(REFERENCE / "llm_baseline.csv")
    if args.gate_expansion:
        gate = read(GATE)["roles"]
        expanded = {role: gate[role]["thresholds"] for role in pools}
        if any(
            set(pools[role]) != set(thresholds["0.67"]["pool"])
            for role, thresholds in expanded.items()
        ):
            raise ValueError("The reproduced gate differs from the archived pool.")
        extra = {
            role: set(thresholds["0.64"]["pool"]) - pools[role].keys()
            for role, thresholds in expanded.items()
        }
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        if args.gate_expansion:
            jobs = [
                executor.submit(
                    collect_gate_role,
                    load_cached_rubric(role),
                    {
                        candidate_id: cv_texts[candidate_id]
                        for candidate_id in sorted(candidate_ids)
                    },
                    keys,
                    args.request_budget_per_role,
                )
                for role, candidate_ids in sorted(extra.items())
            ]
        else:
            jobs = [
                executor.submit(
                    collect_role,
                    load_cached_rubric(role),
                    {candidate_id: cv_texts[candidate_id] for candidate_id in sorted(pool)},
                    keys["deepseek"],
                    args.request_budget_per_role,
                )
                for role, pool in sorted(pools.items())
            ]
        for task in jobs:
            task.result()


if __name__ == "__main__":
    main()
