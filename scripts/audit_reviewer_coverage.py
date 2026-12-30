"""Audit gate retention, excerpt support, and exact frozen input provenance."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from statistics import mean

from dotenv import dotenv_values

from common import ROOT
from assessment import WEIGHTS
from compare_controlled_pairs import journal_summary
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from review_protocol import read, write
from run_full_model_comparison import GATE, MODEL
from run_review_experiments import RequestJournal, mentions

PROTOCOL = ROOT / "results/reviewer_protocol"
RUNS = ROOT / "results/reviewer_runs"
ARCHIVE = ROOT / "runs/run-t067-r3"


def top_weights(scores, count=5):
    """Give the top candidates weight 1. Candidates tied at the edge share what is left."""
    cutoff = sorted(scores.values(), reverse=True)[count - 1]
    higher_count = sum(value > cutoff for value in scores.values())
    tied_count = sum(value == cutoff for value in scores.values())
    return {
        candidate_id: float(value > cutoff)
        + (count - higher_count) / tied_count * (value == cutoff)
        for candidate_id, value in scores.items()
    }


def audit_gate(candidates):
    """Measure how many top candidates stay when the skill filter gets stricter."""
    from analyze import read_scores_csv
    from run_full_model_comparison import LIVE, REFERENCE
    from summarize_model_comparison import expected
    import numpy as np

    gate = read(GATE)
    reference = read_scores_csv(REFERENCE / "llm_baseline.csv")
    ordered = sorted(
        candidates, key=lambda candidate_id: (len(candidates[candidate_id].split()), candidate_id)
    )
    length_groups = {
        candidate_id: (
            "short"
            if position < len(ordered) // 3
            else "medium"
            if position < 2 * len(ordered) // 3
            else "long"
        )
        for position, candidate_id in enumerate(ordered)
    }
    counts = {threshold: Counter() for threshold in ("0.64", "0.67", "0.7")}
    role_reports = {}
    for role, role_gate in gate["roles"].items():
        assessments = read(LIVE / role / "assessment_0.json")
        assessments.update(
            {
                candidate_id: value["deepseek"]
                for candidate_id, value in read(
                    LIVE / role / "gate_expansion" / "assessments.json"
                ).items()
            }
        )
        if set(assessments) != set(role_gate["thresholds"]["0.64"]["pool"]) or set(
            reference[role]
        ) != set(role_gate["thresholds"]["0.67"]["pool"]):
            raise ValueError(f"Gate retention requires matching nested pools for {role}.")
        scores = {
            candidate_id: expected(
                np.array(
                    [
                        [label_probabilities[label] for label in ("none", "partial", "strong")]
                        for label_probabilities in values.values()
                    ]
                )
            )
            for candidate_id, values in assessments.items()
        }
        top_five_weights = top_weights(scores)
        role_reports[role] = {}
        for threshold, gate_result in role_gate["thresholds"].items():
            retained = set(gate_result["pool"])
            counts[threshold].update(length_groups[candidate_id] for candidate_id in retained)
            role_reports[role][threshold] = {
                "retained": len(retained),
                "reference_top_five_fraction": sum(
                    top_five_weights[candidate_id] for candidate_id in retained
                )
                / 5,
            }
    denominators = Counter(length_groups.values())
    return {
        "roles": role_reports,
        "tiers": {
            length_group: {
                "cvs": cv_count,
                "retained_per_threshold": {
                    threshold: count[length_group] for threshold, count in counts.items()
                },
                "role_cv_denominator": cv_count * len(role_reports),
            }
            for length_group, cv_count in denominators.items()
        },
        "mean_model_reference_retention": {
            threshold: mean(
                data[threshold]["reference_top_five_fraction"] for data in role_reports.values()
            )
            for threshold in counts
        },
        "encoder_revision": gate["encoder_revision"],
    }


def audit_excerpts(budget):
    """Ask DeepSeek whether each saved excerpt really supports its label."""
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    key = config.get("CANDIDATE_RANKING_DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("DeepSeek credentials are required for the excerpt audit.")
    directory = RUNS / "reviewer_excerpt_audit"
    journal = RequestJournal(directory, MODEL, budget, {"deepseek": key})
    random_generator = random.Random(20261217)
    records = []
    try:
        for path in sorted(ARCHIVE.glob("*/assessments.json")):
            role = path.parent.name
            rubric = {
                criterion.label: criterion.model_dump()
                for criterion in load_cached_rubric(role).evaluation_criteria
            }
            positive_evaluations = [
                evaluation
                for row in read(path).values()
                for evaluation in row["evaluations"]
                if evaluation["evidence_strength"] in ("partial", "strong")
            ]
            for label in ("partial", "strong"):
                for has_excerpt in (True, False):
                    eligible = [
                        evaluation
                        for evaluation in positive_evaluations
                        if evaluation["evidence_strength"] == label
                        and bool(evaluation["evidence"]) == has_excerpt
                    ]
                    for index, evaluation in enumerate(
                        random_generator.sample(eligible, min(3, len(eligible)))
                    ):
                        supported_label = None
                        if has_excerpt:
                            state = json.dumps(
                                {
                                    "criterion": rubric[evaluation["requirement"]],
                                    "excerpt": evaluation["evidence"],
                                },
                                ensure_ascii=False,
                            )

                            def validate(data):
                                """Accept only one of the three known labels."""
                                if (
                                    not isinstance(data, dict)
                                    or set(data) != {"supported_strength"}
                                    or data["supported_strength"] not in WEIGHTS
                                ):
                                    raise ValueError("Invalid excerpt-support rating.")
                                return data["supported_strength"]

                            supported_label = journal.chat(
                                "Use only the quoted excerpt. Determine the highest strength supported under the supplied rubric. "
                                'Return JSON {"supported_strength":"none|partial|strong"}.',
                                state,
                                ("blind-excerpt", role, label, index),
                                validate,
                            )
                        records.append(
                            {
                                "role": role,
                                "assigned_strength": label,
                                "excerpt_present": has_excerpt,
                                "deepseek_excerpt_strength": supported_label,
                                "supports_assigned_strength": WEIGHTS[supported_label]
                                >= WEIGHTS[label]
                                if supported_label
                                else None,
                            }
                        )
    finally:
        journal.close()
    observed = [row for row in records if row["excerpt_present"]]
    return {
        "sample": len(records),
        "excerpt_present": len(observed),
        "supports_assigned_strength": sum(row["supports_assigned_strength"] for row in observed),
        "sample_policy": "Up to three records per role, positive label, and excerpt-presence stratum",
        "roles": len({row["role"] for row in records}),
        "records": records,
        "journal": journal_summary(directory),
    }


def audit_literal_gate(candidates):
    """Disable semantic matches while retaining the original literal rule and minimum."""
    report = {}
    for role, role_gate in read(GATE)["roles"].items():
        labels = [criterion.label for criterion in load_cached_rubric(role).evaluation_criteria]
        literal = {
            candidate_id
            for candidate_id, cv_text in candidates.items()
            if sum(mentions(cv_text, label) for label in labels) >= min(5, len(labels))
        }
        hybrid = set(role_gate["thresholds"]["0.67"]["pool"])
        if not literal <= hybrid:
            raise ValueError(
                f"Expected literal admissions to be a subset of the hybrid pool for {role}."
            )
        report[role] = {
            "literal_only": len(literal),
            "literal_or_nomic": len(hybrid),
            "screened": len(candidates),
        }
    return report


def input_manifest():
    """List every input file with its fingerprint, so changes can be noticed."""
    sources = {
        "cv": sorted((ROOT / "cv").glob("*.pdf")),
        "posting": sorted((ROOT / "job-profile").glob("*.txt")),
        "rubric": sorted((ROOT / "rubrics").glob("*.json")),
    }
    return {
        input_type: [
            {
                "path": file.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            }
            for file in files
        ]
        for input_type, files in sources.items()
    }


def main():
    """Read the options and save the chosen report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-budget", type=int, default=100)
    parser.add_argument(
        "--literal-gate-only",
        action="store_true",
        help="Run the local admission ablation without API calls.",
    )
    args = parser.parse_args()
    if args.request_budget < 1:
        parser.error("Set a positive request budget.")
    candidates = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    if args.literal_gate_only:
        report = audit_literal_gate(candidates)
        write(PROTOCOL / "literal_gate_ablation.json", report)
        print(
            {key: sum(row[key] for row in report.values()) for key in next(iter(report.values()))}
        )
        return
    gate = audit_gate(candidates)
    excerpts = audit_excerpts(args.request_budget)
    write(
        PROTOCOL / "reviewer_coverage_audit.json",
        {"gate": gate, "excerpt": excerpts, "frozen_input_manifest": input_manifest()},
    )


if __name__ == "__main__":
    main()
