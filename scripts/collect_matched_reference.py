"""Collect a direct model reference for the matched-rubric pilot."""

import argparse
import os
from pathlib import Path

from dotenv import dotenv_values

from common import ROOT
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from review_protocol import identifier, read, write
from run_review_experiments import RequestJournal, pair_prompt


def run(rubric_run, output_folder, model, budget):
    """Ask DeepSeek to choose between the same CV pairs that Jev saw."""
    source_plan = read(rubric_run / "plan.json")
    if source_plan["scenario"] != "pair-archived-rubric":
        raise ValueError("Expected the archived matched-rubric arm.")
    source = read(rubric_run / "pairs.json")["records"]
    orders = {(row["role"], tuple(row["pair"]), row["order"]): row for row in source}
    if len(orders) != 2 * source_plan["controlled_pairs"]:
        raise ValueError("The pilot must contain both orders for each pair.")
    cv_texts = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    jobs = {role: load_cached_rubric(role) for role in source_plan["roles"]}
    plan = {
        "scenario": "direct-matched-deepseek",
        "model": model,
        "pilot_digest": source_plan["input_digest"],
        "orders": len(orders),
    }
    path = output_folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The reference design changed. Use a new directory.")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    key = config.get("CANDIDATE_RANKING_DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("DeepSeek credentials are missing.")
    write(path, plan)
    journal = RequestJournal(output_folder, model, budget, {"deepseek": key})
    records = []
    try:
        for (role, pair, order), row in sorted(orders.items()):
            state, question = pair_prompt(jobs[role], cv_texts[row["left"]], cv_texts[row["right"]])
            context = f"{state}\n\n" + "\n".join(
                f"{label}: {description}" for label, description in question.criteria.items()
            )

            def validate(response):
                """Accept only one of the offered options."""
                label = response["choice"]
                if not isinstance(label, str) or label not in question.criteria:
                    raise ValueError("Invalid reference option.")
                return label

            answer = journal.chat(
                question.instructions + ' Return only JSON {"choice":"left|right|tie"}.',
                context,
                ("matched-reference", role, pair, order, identifier(state)),
                validate,
            )
            records.append(
                {
                    "role": role,
                    "pair": pair,
                    "order": order,
                    "left": row["left"],
                    "right": row["right"],
                    "label": answer,
                }
            )
        write(output_folder / "reference.json", records)
    finally:
        journal.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rubric-run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--model", default="deepseek-flash")
    cli.add_argument("--request-budget", type=int, default=100)
    args = cli.parse_args()
    if args.request_budget < 1:
        cli.error("Set a positive request budget.")
    run(args.rubric_run, args.out, args.model, args.request_budget)
