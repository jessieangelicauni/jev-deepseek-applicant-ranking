"""Compare Jev's labels and rankings with the DeepSeek labels and rankings."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from analyze import (
    accuracy,
    aligned,
    jev_methods,
    per_job_ci,
    read_scores_csv,
    reliability,
    write_csv,
)
from assessment import WEIGHTS
from common import METRICS, ROOT
from llm_baseline import _SYSTEM

LABELS = ("none", "partial", "strong")


def criterion_labels(assessment, candidate):
    """Return {skill: label} for one candidate and check the labels."""
    labels = {}
    for evaluation in assessment["evaluations"]:
        requirement = evaluation["requirement"]
        label = evaluation["evidence_strength"]
        if requirement in labels:
            raise ValueError(f"empty or duplicate criteria: {candidate}")
        if label not in LABELS:
            raise ValueError(f"invalid strength: {candidate}")
        labels[requirement] = label
    if not labels:
        raise ValueError(f"empty or duplicate criteria: {candidate}")
    return labels


def criterion_comparison(jev_assessments, llm_assessments):
    """Compare both models' labels for every skill of every candidate."""
    if set(jev_assessments) != set(llm_assessments):
        raise ValueError("candidate coverage differs between Jev and LLM")
    confusion = np.zeros((3, 3), dtype=int)
    rows = []
    for candidate_id in sorted(jev_assessments):
        jev_labels = criterion_labels(jev_assessments[candidate_id], candidate_id)
        llm_labels = criterion_labels(llm_assessments[candidate_id], candidate_id)
        if set(jev_labels) != set(llm_labels):
            raise ValueError(f"criterion sets differ: {candidate_id}")
        for requirement in sorted(jev_labels):
            jev_label = jev_labels[requirement]
            llm_label = llm_labels[requirement]
            confusion[LABELS.index(llm_label), LABELS.index(jev_label)] += 1
            rows.append(
                [candidate_id, requirement, llm_label, jev_label, int(llm_label == jev_label)]
            )
    total = int(confusion.sum())
    f1_scores = []
    for label_index in range(3):
        denominator = int(confusion[label_index, :].sum() + confusion[:, label_index].sum())
        f1_scores.append(
            2 * confusion[label_index, label_index] / denominator if denominator else 0.0
        )
    return (
        rows,
        confusion,
        {
            "n": total,
            "agreement": float(np.trace(confusion) / total) if total else float("nan"),
            "macro_f1_vs_llm": float(np.mean(f1_scores)),
        },
    )


def candidate_rankings(job, pool, baseline, methods):
    """Make one table row per candidate with each method's rank and score."""
    candidates = sorted(pool, key=lambda candidate: (-baseline[job][candidate], candidate))
    scores = {"llm": baseline[job]}
    for name, method in methods.items():
        scores[name] = method[job]
    ranks = {}
    for name, values in scores.items():
        ranks[name] = rankdata([-values[candidate] for candidate in candidates], method="average")
    rows = []
    for index, candidate in enumerate(candidates):
        row = [job, candidate]
        for name, values in scores.items():
            row.extend([f"{ranks[name][index]:g}", f"{values[candidate]:.6f}"])
        rows.append(row)
    return rows


def save_report_details(output_folder, metadata, label_rows):
    """Save the label totals and the prompt, and add notes to the report."""
    correct_count = sum(row[-1] for row in label_rows)
    decision_count = len(label_rows)
    role_count = metadata["n_roles"]
    write_csv(
        output_folder / "label_accuracy.csv",
        ["aggregation", "label_agreement", "n_correct", "n_decisions", "n_roles"],
        [
            [
                "micro_all_decisions",
                f"{correct_count / decision_count:.6f}",
                correct_count,
                decision_count,
                role_count,
            ],
            [
                "macro_equal_weight_per_role",
                f"{metadata['label_agreement_macro']:.6f}",
                "",
                decision_count,
                role_count,
            ],
        ],
    )
    prompt = (
        "SYSTEM PROMPT\n" + _SYSTEM + "\n\nUSER PROMPT TEMPLATE\n"
        "CRITERIA:\n1. {criterion.label}\n   guidance: {criterion.instructions}\n"
        "   strong: {criterion.strong}\n   partial: {criterion.partial}\n   none: {criterion.none}\n"
        "2. ...\n\nCANDIDATE CV:\n{cv_text}\n\n"
        "Each criterion's instructions and strong/partial/none definitions, and the CV text, "
        "match the current cached Jev assessment requests. API wrappers differ.\n"
        "Scoring: mean(1 for strong, 0.5 for partial, 0 for none); descending order per role.\n"
        "Jev hard uses the same scoring. Probability and final pairwise results are secondary.\n"
    )
    (output_folder / "llm_prompt_template.txt").write_text(prompt, encoding="utf-8")
    metadata.update(
        {
            "full_frozen_pool_coverage": True,
            "prompt_template_file": "llm_prompt_template.txt",
            "label_accuracy_file": "label_accuracy.csv",
            "parser_normalization": "Case-insensitive criterion names; an echoed list-number prefix is removed only when the full name does not match a rubric criterion. Duplicate, unknown or missing criteria are rejected.",
            "invalid_output_retries": "Up to three requests with identical prompts; distinct local cache salts bypass invalid cached output without changing API parameters.",
            "cache_policy": "Identical model, prompt, CV and API parameter requests reuse their cached responses.",
            "ranking_metric_ties": "Spearman and Kendall tau-b account for tied scores. Top-k metrics use stable candidate-ID ordering to break score ties, as implemented in scripts/common.py.",
        }
    )
    audit_path = output_folder / "input_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        expected = metadata["n_role_candidate_pairs"]
        if audit["n_matched"] != expected or audit["n_role_candidate_pairs"] != expected:
            raise ValueError("Input audit does not cover the complete pool")
        metadata["input_audit_file"] = "input_audit.json"
        metadata["input_audit_n_exact_matches"] = expected


def main():
    """Compare the two models and save all result tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "llm_comparison_t067")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    baseline = read_scores_csv(args.baseline_dir / "llm_baseline.csv")
    llm_assessments = json.loads(
        (args.baseline_dir / "criterion_assessments.json").read_text(encoding="utf-8")
    )
    methods, metrics = jev_methods(args.run)
    methods = {name: methods[name] for name in ("jev_hard", "jev_prob", "jev_final")}
    scores_by_job = aligned(methods, baseline)
    if set(scores_by_job) != set(metrics):
        raise ValueError("baseline does not cover every role in the source run")
    label_rows, confusion_rows, coverage_rows, label_stats = [], [], [], {}
    candidate_rows = []
    for job in sorted(metrics):
        pool = set(methods["jev_final"][job])
        if pool != set(baseline[job]) or len(scores_by_job[job][0]) != len(pool):
            raise ValueError(f"baseline does not cover the exact full pool: {job}")
        jev_assessments = json.loads(
            (args.run / job / "assessments.json").read_text(encoding="utf-8")
        )
        labels, confusion, role_stats = criterion_comparison(jev_assessments, llm_assessments[job])
        for candidate_id, assessment in llm_assessments[job].items():
            expected = np.mean(
                [
                    WEIGHTS[evaluation["evidence_strength"]]
                    for evaluation in assessment["evaluations"]
                ]
            )
            if abs(expected - baseline[job][candidate_id]) > 0.00000051:
                raise ValueError(
                    f"baseline CSV score does not match saved labels: {job}/{candidate_id}"
                )
        label_rows.extend([[job, *row] for row in labels])
        confusion_rows.extend(
            [
                [job, llm_label, jev_label, int(confusion[llm_index, jev_index])]
                for llm_index, llm_label in enumerate(LABELS)
                for jev_index, jev_label in enumerate(LABELS)
            ]
        )
        label_stats[job] = role_stats
        coverage_rows.append(
            [job, len(pool), len(scores_by_job[job][0]), role_stats["n"], "complete"]
        )
        candidate_rows.extend(candidate_rankings(job, pool, baseline, methods))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out / "criterion_agreement.csv",
        ["job", "candidate", "criterion", "llm_label", "jev_label", "agree"],
        label_rows,
    )
    write_csv(
        args.out / "criterion_confusion.csv",
        ["job", "llm_label", "jev_label", "count"],
        confusion_rows,
    )
    write_csv(
        args.out / "coverage.csv",
        ["job", "n_pool", "n_compared", "n_criterion_decisions", "status"],
        coverage_rows,
    )
    ranking_header = ["job", "candidate"]
    for name in ("llm", *methods):
        ranking_header.extend([f"{name}_rank", f"{name}_score"])
    write_csv(args.out / "candidate_rankings.csv", ranking_header, candidate_rows)
    print(
        f"Validated {len(scores_by_job)} roles and {sum(row[1] for row in coverage_rows)} role-candidate pairs",
        flush=True,
    )
    agreement_rows, difference_rows, per_job = accuracy(
        methods, baseline, args.n_boot, args.seed, primary="jev_prob"
    )
    write_csv(
        args.out / "ranking_agreement.csv",
        ["method", "metric", "mean", "ci_lo", "ci_hi", "n_jobs"],
        agreement_rows,
    )
    write_csv(
        args.out / "paired_diff.csv",
        ["primary", "other", "metric", "diff", "ci_lo", "ci_hi", "frac_primary_better"],
        difference_rows,
    )
    write_csv(
        args.out / "per_job.csv", ["job", "method", "metric", "value", "n_candidates"], per_job
    )
    ci_rows = per_job_ci(scores_by_job, args.n_boot, args.seed, metrics=("spearman", "kendall_tau"))
    write_csv(
        args.out / "per_job_ci.csv",
        ["job", "method", "metric", "n", "value", "ci_lo", "ci_hi"],
        ci_rows,
    )
    repeat_rows = reliability(metrics)
    write_csv(
        args.out / "reliability.csv",
        ["job", "n_repeats", "repeat_consistency", "mean_kendall_tau"],
        repeat_rows,
    )
    repeat_by_job = {row[0]: row for row in repeat_rows}
    summary_rows = []
    for job in sorted(scores_by_job):
        reference_scores, predictions = scores_by_job[job]
        values = []
        for method in ("jev_hard", "jev_prob", "jev_final"):
            rho_ci = next(
                row
                for row in ci_rows
                if row[0] == job and row[1] == method and row[2] == "spearman"
            )
            values.extend(
                [
                    rho_ci[4],
                    rho_ci[5],
                    rho_ci[6],
                    f"{METRICS['kendall_tau'](predictions[method], reference_scores):.4f}",
                ]
            )
        role_stats, repeated = label_stats[job], repeat_by_job[job]
        summary_rows.append(
            [
                job,
                len(reference_scores),
                role_stats["n"],
                f"{role_stats['agreement']:.4f}",
                f"{role_stats['macro_f1_vs_llm']:.4f}",
                *values,
                *repeated[1:],
            ]
        )
    header = ["job", "n_candidates", "n_criterion_decisions", "label_agreement", "macro_f1_vs_llm"]
    for method in ("jev_hard", "jev_prob", "jev_final"):
        header += [
            f"{method}_spearman",
            f"{method}_rho_ci_lo",
            f"{method}_rho_ci_hi",
            f"{method}_kendall_tau_b",
        ]
    header += ["n_pairwise_repeats", "repeat_consistency", "kendall_tau_between_pairwise_repeats"]
    write_csv(args.out / "summary.csv", header, summary_rows)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": args.run.as_posix(),
        "baseline_dir": args.baseline_dir.as_posix(),
        "primary_comparison": "jev_hard vs LLM hard-label scoring",
        "secondary_comparisons": [
            "jev_prob vs LLM hard-label scoring",
            "existing jev_final vs LLM hard-label scoring",
        ],
        "n_roles": len(scores_by_job),
        "n_role_candidate_pairs": sum(row[1] for row in coverage_rows),
        "n_criterion_decisions": len(label_rows),
        "bootstrap_samples": args.n_boot,
        "seed": args.seed,
        "label_agreement_micro": sum(row[-1] for row in label_rows) / len(label_rows),
        "label_agreement_macro": float(
            np.mean([role_stats["agreement"] for role_stats in label_stats.values()])
        ),
        "macro_f1_vs_llm": float(
            np.mean([role_stats["macro_f1_vs_llm"] for role_stats in label_stats.values()])
        ),
        "baseline_metadata": json.loads(
            (args.baseline_dir / "run_metadata.json").read_text(encoding="utf-8")
        ),
        "interpretation": "Agreement with the rubric-based LLM baseline; not accuracy against human labels.",
        "pairwise_scope": "Existing Jev pairwise results retain the original job-fit prompt; secondary analysis only.",
        "label_metric_scope": "Macro-F1 uses the fixed labels none, partial, strong, with zero for absent labels.",
        "candidate_ranking_ties": "candidate_rankings.csv uses average ranks for tied scores; rows are displayed by LLM score descending, then candidate ID.",
    }
    save_report_details(args.out, metadata, label_rows)
    (args.out / "evaluation_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "roles": len(scores_by_job),
                "label_agreement_macro": metadata["label_agreement_macro"],
                "ranking": [row for row in agreement_rows if row[1] in ("spearman", "kendall_tau")],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
