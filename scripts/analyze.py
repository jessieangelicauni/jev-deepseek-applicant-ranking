"""Small helpers that compare Jev's rankings with the DeepSeek rankings."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from common import METRICS, percentile_ci
from assessment import WEIGHTS


def read_scores_csv(path, score_col="score"):
    """Read a score table into {job: {candidate: score}}."""
    scores_by_job = {}
    with Path(path).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            scores_by_job.setdefault(row["job"], {})[row["candidate"]] = float(row[score_col])
    return scores_by_job


def jev_methods(run_dirs):
    """Load saved Jev runs and build three scores: final, probability, and hard label."""
    methods = {"jev_final": {}, "jev_prob": {}, "jev_hard": {}}
    metrics = {}
    for run_dir in [run_dirs] if isinstance(run_dirs, (str, Path)) else run_dirs:
        _collect_run(Path(run_dir), methods, metrics)
    return methods, metrics


def _collect_run(run_dir, methods, metrics):
    """Add the scores of one saved run to the tables."""
    for job_dir in sorted(
        job_path for job_path in Path(run_dir).iterdir() if (job_path / "ranking.json").exists()
    ):
        job = job_dir.name
        ranking = json.loads((job_dir / "ranking.json").read_text(encoding="utf-8"))
        saved_assessments = json.loads((job_dir / "assessments.json").read_text(encoding="utf-8"))
        metrics[job] = ranking.get("metrics", {})
        methods["jev_final"][job] = {
            row["candidate_id"]: row["final_score"] for row in ranking["rankings"]
        }
        methods["jev_prob"][job], methods["jev_hard"][job] = {}, {}
        for candidate_id, assessment in saved_assessments.items():
            evaluations = assessment["evaluations"]
            if not evaluations:
                continue
            distributions = [crit_probs(evaluation) for evaluation in evaluations]
            methods["jev_prob"][job][candidate_id] = float(
                np.mean(
                    [
                        sum(WEIGHTS[label] * label_chances[label] for label in WEIGHTS)
                        for label_chances in distributions
                    ]
                )
            )
            methods["jev_hard"][job][candidate_id] = float(
                np.mean([WEIGHTS[evaluation["evidence_strength"]] for evaluation in evaluations])
            )


def crit_probs(evaluation):
    """Return the chance of each label. Without saved chances, the chosen label gets 1."""
    probabilities = evaluation.get("probabilities")
    if probabilities:
        return {label: float(probabilities.get(label, 0.0)) for label in WEIGHTS}
    return {label: 1.0 if label == evaluation["evidence_strength"] else 0.0 for label in WEIGHTS}


def aligned(methods, reference):
    """Keep only the candidates that every method and the reference scored, in the same order."""
    jobs = set(reference)
    for method in methods.values():
        jobs.intersection_update(method)
    data = {}
    for job in sorted(jobs):
        candidates = set(reference[job])
        for method in methods.values():
            candidates.intersection_update(method[job])
        candidate_ids = sorted(candidates)
        reference_scores = np.array([reference[job][candidate] for candidate in candidate_ids])
        predictions = {}
        for name, method in methods.items():
            predictions[name] = np.array([method[job][candidate] for candidate in candidate_ids])
        data[job] = reference_scores, predictions
    return data


def per_job_ci(data, n_boot, seed, metrics=("spearman", "ndcg@5_cc")):
    """For each job, repeat the metric on random samples to see how much it can vary."""
    random_generator = np.random.default_rng(seed)
    rows = []
    for job, (reference_scores, scores_by_method) in data.items():
        candidate_count = len(reference_scores)
        sample_indices = [
            random_generator.integers(0, candidate_count, candidate_count) for _ in range(n_boot)
        ]
        for name, method_scores in scores_by_method.items():
            for metric in metrics:
                sampled_values = [
                    METRICS[metric](
                        method_scores[chosen_positions], reference_scores[chosen_positions]
                    )
                    for chosen_positions in sample_indices
                ]
                lower_bound, upper_bound = percentile_ci(sampled_values)
                rows.append(
                    [
                        job,
                        name,
                        metric,
                        candidate_count,
                        f"{METRICS[metric](method_scores, reference_scores):.4f}",
                        f"{lower_bound:.4f}",
                        f"{upper_bound:.4f}",
                    ]
                )
    return rows


def accuracy(methods, reference, n_boot, seed, primary="jev_final"):
    """Average each metric over all jobs and compare the methods with each other."""
    random_generator = np.random.default_rng(seed)
    data = aligned(methods, reference)

    def average_scores(indices):
        """Average every metric over the jobs, using only the picked candidates."""
        averages = {}
        for method in methods:
            for metric, calculate in METRICS.items():
                values = []
                for job, (reference_scores, predictions) in data.items():
                    sample = indices[job]
                    values.append(calculate(predictions[method][sample], reference_scores[sample]))
                averages[method, metric] = (
                    float(np.nanmean(values)) if not np.all(np.isnan(values)) else float("nan")
                )
        return averages

    full_indices = {}
    for job, (reference_scores, predictions) in data.items():
        full_indices[job] = np.arange(len(reference_scores))
    full_scores = average_scores(full_indices)
    samples = []
    for _ in range(n_boot):
        indices = {}
        for job, (reference_scores, predictions) in data.items():
            size = len(reference_scores)
            indices[job] = random_generator.integers(0, size, size)
        samples.append(average_scores(indices))

    rows = []
    differences = []
    for method in methods:
        for metric in METRICS:
            values = [sample[method, metric] for sample in samples]
            lower_bound, upper_bound = percentile_ci(values)
            rows.append(
                [
                    method,
                    metric,
                    f"{full_scores[method, metric]:.4f}",
                    f"{lower_bound:.4f}",
                    f"{upper_bound:.4f}",
                    len(data),
                ]
            )
    for method in methods:
        if method == primary:
            continue
        for metric in METRICS:
            values = [sample[primary, metric] - sample[method, metric] for sample in samples]
            lower_bound, upper_bound = percentile_ci(values)
            valid = np.array(values, dtype=float)
            valid = valid[~np.isnan(valid)]
            fraction_better = float((valid > 0).mean()) if len(valid) else float("nan")
            difference = full_scores[primary, metric] - full_scores[method, metric]
            differences.append(
                [
                    primary,
                    method,
                    metric,
                    f"{difference:.4f}",
                    f"{lower_bound:.4f}",
                    f"{upper_bound:.4f}",
                    f"{fraction_better:.3f}",
                ]
            )
    per_job = []
    for job, (reference_scores, predictions) in data.items():
        for method in methods:
            for metric, calculate in METRICS.items():
                value = calculate(predictions[method], reference_scores)
                per_job.append([job, method, metric, f"{value:.4f}", len(reference_scores)])
    return rows, differences, per_job


def reliability(metrics):
    """Check how similar the rankings are when the same comparison is repeated."""
    rows = []
    for job, job_metrics in metrics.items():
        rankings = job_metrics.get("per_repeat_rankings") or []
        tau_values = []
        for first_ranking, second_ranking in itertools.combinations(rankings, 2):
            second_positions = {
                candidate_id: position for position, candidate_id in enumerate(second_ranking)
            }
            common = [
                candidate_id for candidate_id in first_ranking if candidate_id in second_positions
            ]
            if len(common) >= 3:
                tau_values.append(
                    float(
                        stats.kendalltau(
                            list(range(len(common))),
                            [second_positions[candidate_id] for candidate_id in common],
                        )[0]
                    )
                )
        rows.append(
            [
                job,
                job_metrics.get("n_repeats"),
                ""
                if job_metrics.get("repeat_consistency") is None
                else f"{job_metrics['repeat_consistency']:.4f}",
                f"{np.mean(tau_values):.4f}" if tau_values else "",
            ]
        )
    return rows


def write_csv(path, header, rows):
    """Write a header and rows to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
