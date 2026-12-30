"""Reproduce the paper's supplementary analyses from the frozen run, without API calls."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from analyze import aligned, jev_methods, read_scores_csv
from common import ROOT, percentile_ci, spearman


METHODS = ("jev_hard", "jev_prob", "jev_final")


def fisher_summary(correlations, weights):
    """Combine the correlations of all jobs into one number."""
    fisher_values = np.arctanh(np.clip(correlations, -1 + 1e-12, 1 - 1e-12))
    pooled_fisher_value = float(np.average(fisher_values, weights=weights))
    spread_between_roles = float(np.sum(weights * (fisher_values - pooled_fisher_value) ** 2))
    return {
        "rho": float(np.tanh(pooled_fisher_value)),
        "q": spread_between_roles,
        "i_squared": max(
            0.0, (spread_between_roles - (len(fisher_values) - 1)) / spread_between_roles
        )
        if spread_between_roles
        else 0.0,
    }


def compute_supplement(run_dir, baseline_dir, n_boot=1000, n_subsamples=500, seed=0):
    """Calculate every number that goes into the supplement file."""
    methods, metrics = jev_methods(run_dir)
    methods = {name: methods[name] for name in METHODS}
    baseline = read_scores_csv(baseline_dir / "llm_baseline.csv")
    data = aligned(methods, baseline)
    assert set(data) == set(metrics) == set(baseline)
    for job in data:
        assert all(set(methods[name][job]) == set(baseline[job]) for name in METHODS)
    assert n_boot > 0 and n_subsamples > 0

    weights = np.array(
        [len(reference_scores) - 3 for reference_scores, _ in data.values()], dtype=float
    )
    assert np.all(weights > 0)
    pooled = {}
    for name in METHODS:
        correlations = np.array(
            [
                spearman(scores_by_method[name], reference_scores)
                for reference_scores, scores_by_method in data.values()
            ]
        )
        assert np.isfinite(correlations).all()
        pooled[name] = fisher_summary(correlations, weights)

    random_generator = np.random.default_rng(seed)
    samples = {name: [] for name in METHODS}
    for _ in range(n_boot):
        sampled = {name: [] for name in METHODS}
        for reference_scores, scores_by_method in data.values():
            indices = random_generator.integers(0, len(reference_scores), len(reference_scores))
            for name in METHODS:
                sampled[name].append(
                    spearman(scores_by_method[name][indices], reference_scores[indices])
                )
        for name in METHODS:
            correlations = np.array(sampled[name])
            if np.isfinite(correlations).all():
                samples[name].append(fisher_summary(correlations, weights)["rho"])
    for name in METHODS:
        pooled[name]["ci_lo"], pooled[name]["ci_hi"] = percentile_ci(samples[name])
        pooled[name]["valid_bootstrap_samples"] = len(samples[name])

    # Every method sees the same sampled candidates in each role and draw.
    random_generator = np.random.default_rng(seed)
    pool_size = min(len(reference_scores) for reference_scores, _ in data.values())
    subsamples = {name: [] for name in METHODS}
    for _ in range(n_subsamples):
        scores = {name: [] for name in METHODS}
        for reference_scores, scores_by_method in data.values():
            indices = random_generator.choice(len(reference_scores), pool_size, replace=False)
            for name in METHODS:
                scores[name].append(
                    spearman(scores_by_method[name][indices], reference_scores[indices])
                )
        for name in METHODS:
            subsamples[name].append(float(np.nanmean(scores[name])))
    equal_pool = {}
    for name, values in subsamples.items():
        lower_bound, upper_bound = np.percentile(values, [5, 95])
        equal_pool[name] = {
            "mean_rho": float(np.mean(values)),
            "p05": float(lower_bound),
            "p95": float(upper_bound),
        }

    # Exclude pairs tied under the reference; the reference supplies no winner.
    records = []
    excluded_ties = 0
    n_pairs = 0
    within_cluster_pairs = 0
    all_possible_pairs = 0
    repeat_taus = []
    for job, job_metrics in metrics.items():
        winners = job_metrics["pair_winners"]
        confidences = job_metrics["pair_confidences"]
        assert set(winners) == set(confidences)
        within_cluster_pairs += len(winners)
        n_candidates = len(baseline[job])
        all_possible_pairs += n_candidates * (n_candidates - 1) // 2
        for pair, choices in winners.items():
            first_candidate, second_candidate = pair.split("||")
            probabilities = confidences[pair]
            assert len(choices) == len(probabilities) == job_metrics["n_repeats"]
            assert all(winner in (first_candidate, second_candidate) for winner in choices)
            assert all(0.5 <= probability <= 1 for probability in probabilities)
            score_difference = baseline[job][first_candidate] - baseline[job][second_candidate]
            if abs(score_difference) <= 1e-12:
                excluded_ties += len(choices)
                continue
            n_pairs += 1
            reference_winner = first_candidate if score_difference > 0 else second_candidate
            records.extend(
                (probability, int(winner == reference_winner))
                for winner, probability in zip(choices, probabilities)
            )
        rankings = job_metrics["per_repeat_rankings"]
        for first_ranking, second_ranking in itertools.combinations(rankings, 2):
            assert set(first_ranking) == set(second_ranking)
            positions = {candidate: position for position, candidate in enumerate(second_ranking)}
            repeat_taus.append(
                float(
                    kendalltau(
                        range(len(first_ranking)),
                        [positions[candidate_id] for candidate_id in first_ranking],
                    )[0]
                )
            )

    bins = []
    for index in range(5):
        lower_bound, upper_bound = (5 + index) / 10, (6 + index) / 10
        values = [
            (probability, correct)
            for probability, correct in records
            if lower_bound <= probability and (probability < upper_bound or upper_bound == 1.0)
        ]
        assert values, (lower_bound, upper_bound)
        bins.append(
            {
                "lo": lower_bound,
                "hi": upper_bound,
                "n": len(values),
                "mean_probability": float(np.mean([probability for probability, _ in values])),
                "agreement": float(np.mean([correct for _, correct in values])),
            }
        )
    assert sum(bin_summary["n"] for bin_summary in bins) == len(records)
    calibration_error = sum(
        bin_summary["n"] * abs(bin_summary["mean_probability"] - bin_summary["agreement"])
        for bin_summary in bins
    ) / len(records)
    sources = [Path(__file__), baseline_dir / "llm_baseline.csv"]
    for job in data:
        sources.extend(
            run_dir / job / filename for filename in ("assessments.json", "ranking.json")
        )
    return {
        "source_run": run_dir.relative_to(ROOT).as_posix(),
        "baseline_dir": baseline_dir.relative_to(ROOT).as_posix(),
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
        "n_roles": len(data),
        "seed": seed,
        "n_bootstrap": n_boot,
        "fisher_pooled": pooled,
        "fisher_interpretation": "Descriptive Fisher-z summary weighted by n-3; roles share CVs and an LLM reference.",
        "equal_pool_size": pool_size,
        "n_subsamples": n_subsamples,
        "equal_pool": equal_pool,
        "subsample_interpretation": "Mean and central 90% of 500 subsample estimates, not a confidence interval.",
        "pairwise": {
            "n_decisions": len(records),
            "n_unique_role_pairs": n_pairs,
            "excluded_tied_reference_decisions": excluded_ties,
            "agreement": float(np.mean([correct for _, correct in records])),
            "mean_probability": float(np.mean([probability for probability, _ in records])),
            "ece": calibration_error,
            "bins": bins,
            "interpretation": "Pooled repeat decisions against the rubric-based LLM, excluding reference ties. Decisions are dependent and do not establish human calibration.",
        },
        "within_cluster_pairs_per_repeat": within_cluster_pairs,
        "all_possible_role_pairs_per_repeat": all_possible_pairs,
        "mean_repeat_tau": float(np.mean(repeat_taus)),
    }


def main():
    """Read the options, calculate the numbers, and save them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "run-t067-r3")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "results" / "llm_baseline_t067")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "llm_comparison_t067" / "manuscript_supplement.json",
    )
    args = parser.parse_args()
    result = compute_supplement(args.run.resolve(), args.baseline_dir.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
