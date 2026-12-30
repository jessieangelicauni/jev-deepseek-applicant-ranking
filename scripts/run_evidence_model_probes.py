"""Compare criterion decisions and excerpt retrieval on controlled synthetic CV snippets."""

import os
from collections import Counter

from dotenv import dotenv_values

from common import ROOT
from assessment import find_evidence, make_questions
from compare_controlled_pairs import journal_summary
from models import Candidate, JobProfile
from review_protocol import write
from run_full_model_comparison import MODEL
from run_local_review_pilot import LABELS, criterion_baseline, rubric_from_labels
from run_review_experiments import RequestJournal

CONCRETE = {
    "Python": (
        "Built and deployed Python ETL scripts for a production data pipeline.",
        "Built and deployed production ETL scripts using CPython 3.11.",
        "Developed production data pipelines using Java.",
    ),
    "SQL": (
        "Authored and optimized SQL joins for a production analytics dashboard.",
        "Authored and optimized SELECT queries and joins in PostgreSQL for a production dashboard.",
        "Built a production dashboard using spreadsheet formulas.",
    ),
    "Kubernetes": (
        "Managed deployments and incident recovery in a production Kubernetes cluster.",
        "Managed production deployments and pod restarts using kubectl and Helm.",
        "Maintained production virtual machines without a container orchestrator.",
    ),
}


def cases():
    """List the short example CVs with the label each one should get."""
    for skill, (direct, paraphrase, unrelated) in CONCRETE.items():
        for scenario, snippet, target, excerpt in (
            ("direct", direct, "strong", True),
            ("paraphrase", paraphrase, "strong", False),
            ("weak", f"Skills: {skill}", "partial", True),
            ("negated", f"I have no practical experience with {skill}.", "none", False),
            ("unrelated", unrelated, "none", False),
            ("mixed", f"I did not use {skill} in a course. {direct}", "strong", True),
        ):
            yield skill, scenario, snippet, target, excerpt


def run():
    """Give the example CVs to both models and save their answers."""
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        name: config.get(f"CANDIDATE_RANKING_{name.upper()}_API_KEY")
        for name in ("deepseek", "jev")
    }
    if not all(keys.values()):
        raise ValueError("Both provider credentials are required.")
    directory = ROOT / "results/reviewer_runs/evidence_model_probes"
    journal = RequestJournal(directory, MODEL, 60, keys)
    records = []
    try:
        for skill, scenario, snippet, target, expected_excerpt in cases():
            job = JobProfile(
                id=f"probe-{skill}", raw_text="", evaluation_criteria=rubric_from_labels([skill])
            )
            questions = make_questions(job)
            candidate_id = f"{skill}-{scenario}"
            candidate = Candidate(id=candidate_id, raw_text=snippet)
            jev_label = journal.jev(snippet, questions, ("evidence-probe", candidate_id))[
                questions[0].key
            ]["label"]
            deepseek_probabilities = criterion_baseline(
                journal,
                job.id,
                [criterion.model_dump() for criterion in job.evaluation_criteria],
                snippet,
                candidate_id,
            )["1"]
            deepseek_label = max(LABELS, key=deepseek_probabilities.__getitem__)
            excerpt = find_evidence(candidate, skill)
            records.append(
                {
                    "skill": skill,
                    "scenario": scenario,
                    "snippet": snippet,
                    "designed_label": target,
                    "expected_literal_excerpt": expected_excerpt,
                    "jev": jev_label,
                    "deepseek": deepseek_label,
                    "excerpt": excerpt,
                }
            )
    finally:
        journal.close()
    counts = Counter()
    for row in records:
        counts.update(
            jev_correct=int(row["jev"] == row["designed_label"]),
            deepseek_correct=int(row["deepseek"] == row["designed_label"]),
            model_agreement=int(row["jev"] == row["deepseek"]),
            expected_excerpt_behavior=int(bool(row["excerpt"]) == row["expected_literal_excerpt"]),
        )
    write(
        ROOT / "results/reviewer_protocol/evidence_model_probes.json",
        {"cases": records, "counts": dict(counts), "journal": journal_summary(directory)},
    )


if __name__ == "__main__":
    run()
