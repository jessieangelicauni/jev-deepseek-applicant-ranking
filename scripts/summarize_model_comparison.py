"""Summarize matched live Jev and DeepSeek assessments and the nested gate sweep."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from analyze import read_scores_csv
from assessment import WEIGHTS
from common import METRICS, ROOT
from compare_controlled_pairs import journal_summary
from llm_baseline import load_cached_rubric
from review_protocol import read, write
from run_full_model_comparison import GATE, LIVE, REFERENCE, REPEATS

LABELS = ("none", "partial", "strong")
FRESH = ROOT / "results/reviewer_runs/fresh_assessment/roles"
REPORT = ROOT / "results/reviewer_protocol/full_model_comparison.json"


def as_vectors(jev, deepseek, criterion_count):
    """Put both models' answers in the same skill order."""
    jev_keys = [f"criterion_{position}_evidence_strength" for position in range(criterion_count)]
    deepseek_keys = [str(position + 1) for position in range(criterion_count)]
    if set(jev) != set(jev_keys) or set(deepseek) != set(deepseek_keys):
        raise ValueError("The models must score every aligned criterion exactly once.")
    jev_answers = [jev[key] for key in jev_keys]
    deepseek_answers = [deepseek[key] for key in deepseek_keys]
    return (
        [answer["label"] for answer in jev_answers],
        [max(LABELS, key=answer.__getitem__) for answer in deepseek_answers],
        np.array([[answer["probabilities"][label] for label in LABELS] for answer in jev_answers]),
        np.array([[answer[label] for label in LABELS] for answer in deepseek_answers]),
    )


def expected(probabilities):
    """Turn the label chances of one CV into one score."""
    return float((probabilities @ [WEIGHTS[label] for label in LABELS]).mean())


def brier_against(probabilities, labels):
    """Measure how far the predicted chances are from the true labels. 0 is perfect."""
    target = np.array([[option == label for option in LABELS] for label in labels])
    return float(np.square(probabilities - target).sum(axis=1).mean())


def quarter_grid(probabilities):
    """Round the chances to quarters while keeping their total at 1."""
    quarters = 4 * probabilities
    whole_quarters = np.floor(quarters).astype(int)
    for quarter_row, remainder in zip(whole_quarters, quarters - whole_quarters, strict=True):
        missing = 4 - quarter_row.sum()
        quarter_row[np.argsort(-remainder, kind="stable")[:missing]] += 1
    return whole_quarters / 4


def ranks(first_scores, second_scores):
    """Compare two rankings of the same CVs."""
    if first_scores.keys() != second_scores.keys():
        raise ValueError("Rank metrics must use matching CV IDs.")
    candidate_ids = sorted(first_scores)
    metric_values = {
        name: METRICS[name](
            [first_scores[candidate_id] for candidate_id in candidate_ids],
            [second_scores[candidate_id] for candidate_id in candidate_ids],
        )
        for name in ("spearman", "kendall_tau")
    }
    return {
        name: float(value) if np.isfinite(value) else None for name, value in metric_values.items()
    }


def mean_ranks(comparisons):
    """Average the ranking similarity and skip missing values."""
    return {
        metric: mean(values) if values else None
        for metric in ("spearman", "kendall_tau")
        for values in [
            [comparison[metric] for comparison in comparisons if comparison[metric] is not None]
        ]
    }


def agreement_ci(by_cv, measure, denominators, cv_order=None):
    """Resample the CVs many times to find a 95% range for the agreement."""
    ordered = sorted(by_cv) if cv_order is None else cv_order
    counts = np.array([by_cv[candidate_id][measure] for candidate_id in ordered])
    totals = np.array([by_cv[candidate_id][denominators] for candidate_id in ordered])
    weights = np.random.default_rng(2026).multinomial(
        len(ordered), np.full(len(ordered), 1 / len(ordered)), size=4000
    )
    distribution = (weights @ counts) / (weights @ totals)
    return np.percentile(distribution, [2.5, 97.5]).tolist()


def count_journals(journals):
    """Add up the request counts of several journals."""
    counts = Counter()
    for journal in journals:
        counts.update(
            {
                (attempt_count["model"], attempt_count["status"]): attempt_count["count"]
                for attempt_count in journal["attempts_by_status"]
            }
        )
    return [
        {"model": model, "status": status, "count": count}
        for (model, status), count in sorted(
            counts.items(), key=lambda entry: (entry[0][0] or "", entry[0][1])
        )
    ]


def summarize():
    """Compare both models on labels, rankings, and repeated answers."""
    reference = read_scores_csv(REFERENCE / "llm_baseline.csv")
    archived_labels = read(REFERENCE / "criterion_assessments.json")
    gate = read(GATE)["roles"]
    role_results, gate_results = {}, {}
    totals, paired_cvs = Counter(), defaultdict(Counter)
    confusion = np.zeros((3, 3), dtype=int)
    counts_by_gate = defaultdict(Counter)
    for role, archived_scores in sorted(reference.items()):
        role_folder = LIVE / role
        criteria = load_cached_rubric(role).evaluation_criteria
        candidate_ids = sorted(archived_scores)
        jev_runs = [
            read(FRESH / role / f"{repeat}.json")["assessment"] for repeat in range(REPEATS)
        ]
        deepseek_runs = [
            read(role_folder / f"assessment_{repeat}.json") for repeat in range(REPEATS)
        ]
        listwise_result = read(role_folder / "listwise.json")
        if any(
            set(records) != set(candidate_ids)
            for records in (*jev_runs, *deepseek_runs, listwise_result["relevance"])
        ):
            raise ValueError(f"Pool mismatch for {role}.")
        scores = [{"jev": {}, "jev_quarters": {}, "deepseek": {}} for _ in range(REPEATS)]
        role_counts, first_repeat = Counter(), {}
        for candidate_id in candidate_ids:
            reference_by_criterion = {
                evaluation["requirement"]: evaluation["evidence_strength"]
                for evaluation in archived_labels[role][candidate_id]["evaluations"]
            }
            reference_labels = [reference_by_criterion[criterion.label] for criterion in criteria]
            previous = None
            for repeat, (jev_run, deepseek_run) in enumerate(
                zip(jev_runs, deepseek_runs, strict=True)
            ):
                jev_labels, deepseek_labels, jev_probabilities, deepseek_probabilities = as_vectors(
                    jev_run[candidate_id], deepseek_run[candidate_id], len(criteria)
                )
                criterion_count = len(jev_labels)
                matches = sum(
                    first_label == second_label
                    for first_label, second_label in zip(jev_labels, deepseek_labels, strict=True)
                )
                role_counts.update(
                    matched=matches,
                    judgments=criterion_count,
                    deepseek_max_ties=int(
                        (
                            (
                                deepseek_probabilities
                                == deepseek_probabilities.max(axis=1, keepdims=True)
                            ).sum(axis=1)
                            > 1
                        ).sum()
                    ),
                    jev_ref_brier_total=criterion_count
                    * brier_against(jev_probabilities, reference_labels),
                    deepseek_ref_brier_total=criterion_count
                    * brier_against(deepseek_probabilities, reference_labels),
                    model_probability_distance=float(
                        np.square(jev_probabilities - deepseek_probabilities).sum()
                    ),
                )
                role_counts.update(
                    jev_any_deepseek_max=sum(
                        bool(row[LABELS.index(label)] == row.max())
                        for row, label in zip(deepseek_probabilities, jev_labels, strict=True)
                    )
                )
                paired_cvs[candidate_id].update(matched=matches, judgments=criterion_count)
                for first_label, second_label in zip(jev_labels, deepseek_labels, strict=True):
                    confusion[LABELS.index(first_label), LABELS.index(second_label)] += 1
                scores[repeat]["jev"][candidate_id], scores[repeat]["deepseek"][candidate_id] = (
                    expected(jev_probabilities),
                    expected(deepseek_probabilities),
                )
                jev_quarters = quarter_grid(jev_probabilities)
                scores[repeat]["jev_quarters"][candidate_id] = expected(jev_quarters)
                if previous is None:
                    first_repeat[candidate_id] = (matches, criterion_count)
                else:
                    (
                        earlier_jev_labels,
                        earlier_deepseek_labels,
                        earlier_jev_probabilities,
                        earlier_deepseek_probabilities,
                        earlier_jev_quarters,
                    ) = previous
                    jev_matches, deepseek_matches = (
                        sum(
                            first_label == second_label
                            for first_label, second_label in zip(before, after, strict=True)
                        )
                        for before, after in (
                            (earlier_jev_labels, jev_labels),
                            (earlier_deepseek_labels, deepseek_labels),
                        )
                    )
                    role_counts.update(
                        jev_repeat_matches=jev_matches,
                        deepseek_repeat_matches=deepseek_matches,
                        repeat_judgments=criterion_count,
                        jev_repeat_probability_distance=float(
                            np.square(earlier_jev_probabilities - jev_probabilities).sum()
                        ),
                        deepseek_repeat_probability_distance=float(
                            np.square(earlier_deepseek_probabilities - deepseek_probabilities).sum()
                        ),
                        jev_quarters_repeat_matches=int(
                            (
                                earlier_jev_quarters.argmax(axis=1) == jev_quarters.argmax(axis=1)
                            ).sum()
                        ),
                        jev_repeat_strength_variance_total=float(
                            np.square(
                                (earlier_jev_probabilities - jev_probabilities) @ [0, 0.5, 1]
                            ).sum()
                            / 4
                        ),
                        deepseek_repeat_strength_variance_total=float(
                            np.square(
                                (earlier_deepseek_probabilities - deepseek_probabilities)
                                @ [0, 0.5, 1]
                            ).sum()
                            / 4
                        ),
                    )
                    paired_cvs[candidate_id].update(
                        repeat_delta=jev_matches - deepseek_matches,
                        repeat_judgments=criterion_count,
                    )
                previous = (
                    jev_labels,
                    deepseek_labels,
                    jev_probabilities,
                    deepseek_probabilities,
                    jev_quarters,
                )
        cross_model_ranks = [
            ranks(run_scores["jev"], run_scores["deepseek"]) for run_scores in scores
        ]
        ranking_to_archive = {
            model: [ranks(run_scores[model], archived_scores) for run_scores in scores]
            for model in ("jev", "deepseek")
        }
        ranking_to_archive["listwise"] = ranks(listwise_result["relevance"], archived_scores)
        role_results[role] = {
            "observations": len(candidate_ids),
            "criterion_count": len(criteria),
            "counts": dict(role_counts),
            "cross_model_ranks": cross_model_ranks,
            "ranking_to_archive": ranking_to_archive,
            "repeat_rank_agreement": {
                name: ranks(scores[0][name], scores[1][name]) for name in scores[0]
            },
            "listwise_calls": len(listwise_result["lists"]),
            "journal": journal_summary(role_folder),
        }
        totals.update(role_counts)

        expansion_folder = role_folder / "gate_expansion"
        extra_answers = read(expansion_folder / "assessments.json")
        thresholds = gate[role]["thresholds"]
        if set(extra_answers) != set(thresholds["0.64"]["pool"]) - set(candidate_ids):
            raise ValueError(f"Expanded gate membership differs for {role}.")
        expanded_scores = {name: records.copy() for name, records in scores[0].items()}
        for candidate_id, row in extra_answers.items():
            jev_labels, deepseek_labels, jev_probabilities, deepseek_probabilities = as_vectors(
                row["jev"], row["deepseek"], len(criteria)
            )
            expanded_scores["jev"][candidate_id], expanded_scores["deepseek"][candidate_id] = (
                expected(jev_probabilities),
                expected(deepseek_probabilities),
            )
            first_repeat[candidate_id] = (
                sum(
                    first_label == second_label
                    for first_label, second_label in zip(jev_labels, deepseek_labels, strict=True)
                ),
                len(jev_labels),
            )
        rows = {}
        for threshold, gate_row in thresholds.items():
            selected = gate_row["pool"]
            if len(selected) != len(set(selected)) or not set(selected) <= first_repeat.keys():
                raise ValueError(f"Invalid nested CV pool for {role}, {threshold}.")
            matched = sum(first_repeat[candidate_id][0] for candidate_id in selected)
            judgments = sum(first_repeat[candidate_id][1] for candidate_id in selected)
            rows[threshold] = {
                "observations": len(selected),
                "matched": matched,
                "judgments": judgments,
                **ranks(
                    *(
                        {
                            candidate_id: expanded_scores[model][candidate_id]
                            for candidate_id in selected
                        }
                        for model in ("jev", "deepseek")
                    )
                ),
            }
            counts_by_gate[threshold].update(
                observations=len(selected), matched=matched, judgments=judgments
            )
        gate_results[role] = {
            "new_observations": len(extra_answers),
            "thresholds": rows,
            "journal": journal_summary(expansion_folder),
        }

    return {
        "labels": list(LABELS),
        "roles": role_results,
        "overall_counts": dict(totals),
        "confusion_jev_rows_deepseek_columns": confusion.tolist(),
        "unique_cvs": len(paired_cvs),
        "ci_95_cv_bootstrap": {
            "model_label_agreement": agreement_ci(paired_cvs, "matched", "judgments"),
            "jev_minus_deepseek_repeat_agreement": agreement_ci(
                paired_cvs, "repeat_delta", "repeat_judgments"
            ),
        },
        "cross_model_ranks": [
            mean_ranks([row["cross_model_ranks"][repeat] for row in role_results.values()])
            for repeat in range(REPEATS)
        ],
        "ranks_vs_archive": {
            name: [
                mean_ranks(
                    [row["ranking_to_archive"][name][repeat] for row in role_results.values()]
                )
                for repeat in range(REPEATS)
            ]
            for name in ("jev", "deepseek")
        },
        "listwise_vs_archive": mean_ranks(
            [role["ranking_to_archive"]["listwise"] for role in role_results.values()]
        ),
        "repeat_ranks": {
            name: mean_ranks([row["repeat_rank_agreement"][name] for row in role_results.values()])
            for name in ("jev", "jev_quarters", "deepseek")
        },
        "range_journals": count_journals([role["journal"] for role in role_results.values()]),
        "gate": {
            "roles": gate_results,
            "thresholds": {
                threshold: {
                    **counts,
                    **mean_ranks(
                        [
                            gate_result["thresholds"][threshold]
                            for gate_result in gate_results.values()
                        ]
                    ),
                }
                for threshold, counts in counts_by_gate.items()
            },
            "journals": count_journals([role["journal"] for role in gate_results.values()]),
        },
    }


if __name__ == "__main__":
    write(REPORT, summarize())
