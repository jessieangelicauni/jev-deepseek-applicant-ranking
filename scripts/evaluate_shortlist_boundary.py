"""Evaluate capped pairwise selection on archived and live model-reference cohorts."""

import argparse
import csv
import itertools
import json
import os
import sqlite3
from collections import defaultdict
from math import sqrt
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
from dotenv import dotenv_values

from analyze import crit_probs, jev_methods, read_scores_csv
from analyze_review import BASELINE, RUN, SavedPairResponses
from assessment import WEIGHTS, make_questions, mentions
from common import ROOT, METRICS, ndcg_at_k
from compare_controlled_pairs import journal_summary
from models import Assessment, JobProfile
from ranking import (
    TIE_GAP,
    group_ties,
    keep_inside_cluster,
    pair_order,
    pair_request,
    rank_candidates,
)
from review_protocol import identifier, read, write
from run_review_experiments import RequestJournal, aggregate_scores, listwise, llm_assessment

RUNS = ROOT / "results/reviewer_runs"
REPORT = ROOT / "results/reviewer_protocol/shortlist_boundary_summary.json"
CAP = 3
POLICIES = ("margin", "variance", "random")
MODEL = "deepseek-flash"


def mean_strength_variance(distributions):
    """Average per-criterion categorical variance, used as a ranking feature."""
    return mean(
        max(
            0.0,
            sum(
                WEIGHTS[label] ** 2 * probability
                for label, probability in label_probabilities.items()
            )
            - sum(
                WEIGHTS[label] * probability for label, probability in label_probabilities.items()
            )
            ** 2,
        )
        for label_probabilities in distributions
    )


def ranking(scores):
    """Order candidates from the highest score to the lowest."""
    return sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))


def select_pairs(base_scores, score_variances, role, policies=POLICIES):
    """Pick the pairs near fifth place that are worth comparing directly."""
    ordered = ranking(base_scores)
    clusters = group_ties(
        {candidate_id: base_scores[candidate_id] for candidate_id in ordered}, TIE_GAP
    )
    cluster_numbers = {
        candidate_id: index for index, cluster in enumerate(clusters) for candidate_id in cluster
    }
    pairs = [
        tuple(sorted((first_candidate, second_candidate)))
        for first_candidate, second_candidate in itertools.product(ordered[2:5], ordered[5:8])
        if cluster_numbers[first_candidate] == cluster_numbers[second_candidate]
    ]

    def score_gap(pair):
        """Return how far apart the two scores are."""
        first_candidate, second_candidate = pair
        return abs(base_scores[first_candidate] - base_scores[second_candidate])

    priority = {
        "margin": lambda pair: (score_gap(pair), pair),
        "variance": lambda pair: (
            score_gap(pair) / max(0.01, sqrt(score_variances[pair[0]] + score_variances[pair[1]])),
            score_gap(pair),
            pair,
        ),
        "random": lambda pair: identifier("fixed-random-2026", role, pair),
    }
    return clusters, {name: sorted(pairs, key=priority[name])[:CAP] for name in policies}


def adjust(base_scores, clusters, pairs, probabilities):
    """Move scores a little, based on who won each pair."""
    credit_values = defaultdict(list)
    for first_candidate, second_candidate in pairs:
        probability = probabilities[first_candidate, second_candidate]
        credit_values[first_candidate].append(probability - 0.5)
        credit_values[second_candidate].append(0.5 - probability)
    adjusted = {
        **base_scores,
        **{
            candidate_id: base_scores[candidate_id] + TIE_GAP / 2 * mean(values)
            for candidate_id, values in credit_values.items()
        },
    }
    return keep_inside_cluster(clusters, base_scores, adjusted)


def evaluate(base_scores, score_variances, role, ask_probabilities):
    """Score the candidates with every way of picking pairs."""
    clusters, pairs_by_policy = select_pairs(base_scores, score_variances, role)
    probabilities = ask_probabilities(
        sorted(set(itertools.chain.from_iterable(pairs_by_policy.values())))
    )
    methods = {"probability": base_scores}
    call_counts = {"probability": 0}
    for policy, pairs in pairs_by_policy.items():
        for pair_limit in (1, CAP):
            name = f"{policy}_{pair_limit}"
            methods[name] = adjust(base_scores, clusters, pairs[:pair_limit], probabilities)
            call_counts[name] = len(pairs[:pair_limit])
    return methods, call_counts, pairs_by_policy


def metrics(prediction, reference):
    """Compare the predicted scores with the reference scores."""
    if set(prediction) != set(reference):
        raise ValueError("Prediction and reference pools differ.")
    candidate_ids = sorted(reference)
    scores, gains = (
        [series[candidate_id] for candidate_id in candidate_ids]
        for series in (prediction, reference)
    )
    result = {
        name: METRICS[name](scores, gains) for name in ("ndcg@5", "p@5", "ndcg@5_cc", "p@5_cc")
    }
    return {name: float(value) if np.isfinite(value) else None for name, value in result.items()}


def cv_bootstrap(predictions, reference, draw_count=2000):
    """Resample the CVs many times to see how much the differences can vary."""
    comparisons = (
        ("margin_3", "probability"),
        ("variance_3", "probability"),
        ("variance_3", "margin_3"),
        ("variance_3", "tournament_run1"),
    )
    all_ids = sorted(
        {
            candidate_id
            for reference_scores in reference.values()
            for candidate_id in reference_scores
        }
    )
    indices = {candidate_id: position for position, candidate_id in enumerate(all_ids)}
    random_generator = np.random.default_rng(2026)
    weights = random_generator.multinomial(
        len(all_ids), np.full(len(all_ids), 1 / len(all_ids)), size=draw_count
    )
    sampled_scores = {
        name: np.full((draw_count, len(reference)), np.nan)
        for name in {method for pair in comparisons for method in pair}
    }
    for column, (role, reference_scores) in enumerate(reference.items()):
        candidate_ids = sorted(reference_scores)
        role_weights = weights[:, [indices[candidate_id] for candidate_id in candidate_ids]]
        targets = np.array([reference_scores[candidate_id] for candidate_id in candidate_ids])
        scores = {
            name: np.array(
                [predictions[role][name][candidate_id] for candidate_id in candidate_ids]
            )
            for name in sampled_scores
        }
        for draw_index, cv_counts in enumerate(role_weights):
            chosen_positions = np.repeat(np.arange(len(candidate_ids)), cv_counts)
            if len(chosen_positions) >= 5:
                for name, method_scores in scores.items():
                    sampled_scores[name][draw_index, column] = ndcg_at_k(
                        method_scores[chosen_positions], targets[chosen_positions], 5
                    )
    intervals = {}
    for first_method, second_method in comparisons:
        differences = sampled_scores[first_method] - sampled_scores[second_method]
        valid = np.isfinite(differences).any(axis=1)
        averages = np.nanmean(differences[valid], axis=1)
        intervals[f"{first_method}_minus_{second_method}"] = np.percentile(
            averages, [2.5, 97.5]
        ).tolist()
    return intervals


def archive():
    """Replay the experiment from saved answers, without API calls."""
    reference = read_scores_csv(BASELINE / "llm_baseline.csv")
    archived, outcomes = jev_methods(RUN)
    predictions, rows, source_manifest = {}, {}, {}
    for role, gains in sorted(reference.items()):
        record = read(RUN / role / "ranking.json")
        assessments = read(RUN / role / "assessments.json")
        base_scores = archived["jev_prob"][role]
        variance = {
            candidate_id: mean_strength_variance(
                crit_probs(evaluation) for evaluation in assessment["evaluations"]
            )
            for candidate_id, assessment in assessments.items()
        }
        winners, confidence = (outcomes[role][key] for key in ("pair_winners", "pair_confidences"))

        def fetch(pairs):
            """Return the chance that the first candidate of each pair wins."""
            result = {}
            for pair in pairs:
                key = "||".join(pair)
                probability = confidence[key][0]
                result[pair] = probability if winners[key][0] == pair[0] else 1 - probability
            return result

        methods, calls, selected = evaluate(base_scores, variance, role, fetch)
        # The existing replay uses the original score adjustment and request order.
        responses = {key: list(zip(winners[key], confidence[key], strict=True)) for key in winners}
        saved = SavedPairResponses(responses, (0,))
        methods["tournament_run1"], _ = rank_candidates(
            SimpleNamespace(id=role, raw_text=""),
            {
                candidate_id: Assessment.model_validate(record)
                for candidate_id, record in assessments.items()
            },
            saved,
            1,
            {candidate_id: candidate_id for candidate_id in base_scores},
        )
        methods["tournament_pooled"] = archived["jev_final"][role]
        methods["hard"] = archived["jev_hard"][role]
        calls.update(tournament_run1=len(winners), tournament_pooled=3 * len(winners), hard=0)
        predictions[role] = methods
        rows[role] = role_report(methods, calls, gains, selected)
        source_manifest[role] = identifier(record, assessments, gains)
    return {
        "roles": rows,
        "macro": macro(rows),
        "archive_input_digests": source_manifest,
        "conditional_cv_bootstrap_95": cv_bootstrap(predictions, reference),
        "bootstrap_draws": 2000,
        "bootstrap_seed": 2026,
    }


def role_report(methods, calls, gains, selected):
    """Put the results of one role in one record."""
    probability_top = set(ranking(methods["probability"])[:5])
    return {
        "pool": len(gains),
        "pairs_by_policy": selected,
        "methods": {
            name: {
                **metrics(scores, gains),
                "pair_calls": calls[name],
                "top_five_replacements": len(set(ranking(scores)[:5]) - probability_top),
            }
            for name, scores in methods.items()
        },
    }


def macro(rows):
    """Average the results over all roles."""
    names = next(iter(rows.values()))["methods"]
    result = {}
    for name in names:
        records = [row["methods"][name] for row in rows.values()]
        result[name] = {}
        for field in (
            "ndcg@5",
            "p@5",
            "ndcg@5_cc",
            "p@5_cc",
            "top_five_replacements",
            "pair_calls",
        ):
            values = [item[field] for item in records if item[field] is not None]
            result[name][field] = (
                (sum(values) if field in ("pair_calls", "top_five_replacements") else mean(values))
                if values
                else None
            )
    return result


def live_inputs(mode):
    """Load the CVs, jobs, and saved scores for a live experiment."""
    from llm_baseline import load_cached_rubric
    from pipeline import load_candidates
    from run_local_review_pilot import rubric_from_labels, technical_posting

    cv_texts = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    if mode == "fresh":
        reference = read_scores_csv(BASELINE / "llm_baseline.csv")
        jobs = {role: load_cached_rubric(role) for role in sorted(reference)}
        cohorts = {
            role: [
                read(RUNS / "fresh_assessment" / "roles" / role / f"{repetition}.json")
                for repetition in range(2)
            ]
            for role in jobs
        }
    else:
        gate = read(RUNS / "deepseek_heldout" / "summary.json")["output"]
        with (ROOT / "job-profile/clean_jobs.csv").open(encoding="utf-8-sig", newline="") as handle:
            postings = {
                row["id"]: technical_posting(row["description"])
                for row in csv.DictReader(handle)
                if row["id"] in gate
            }
        jobs = {
            role: JobProfile(
                id=f"heldout-{role}",
                raw_text=postings[role],
                evaluation_criteria=rubric_from_labels(gate[role]["rubric_labels"]),
            )
            for role in sorted(gate)
        }
        archived = read_scores_csv(BASELINE / "llm_baseline.csv")
        unseen = set(cv_texts) - set().union(*(set(scores) for scores in archived.values()))
        reference = {}
        for role in jobs:
            reported = read(RUNS / "deepseek_heldout_probe" / "roles" / f"{role}.json")["scores"]
            if (
                set(reported) != unseen
                or len(reported) != gate[role]["evaluated_cvs"]
                or role in archived
            ):
                raise ValueError(
                    f"The held-out cohort does not match the disjoint pool for posting {role}."
                )
            reference[role] = dict.fromkeys(sorted(unseen))
        cohorts = {role: [None, None] for role in jobs}
    return cv_texts, jobs, reference, cohorts


def deepseek_labels(journal, role, job, cv_text, candidate_id):
    """Ask DeepSeek for one label per skill."""
    from llm_baseline import _SYSTEM, build_prompt, parse_answers

    rows = journal.chat(
        _SYSTEM,
        build_prompt(job, cv_text),
        ("boundary-heldout-reference-labels", role, candidate_id),
        lambda data: parse_answers(json.dumps(data), job),
    )
    return [item["evidence_strength"] for item in rows]


def criterion_brier(answers, labels, keys):
    """Measure how far the predicted chances are from the reference labels."""
    return mean(
        sum(
            (answers[candidate_id][key]["probabilities"][label] - (label == target)) ** 2
            for label in WEIGHTS
        )
        for candidate_id in labels
        for key, target in zip(keys, labels[candidate_id], strict=True)
    )


def request_profiles(directory):
    """Summarize the time and tokens of the saved requests."""
    database = (directory / "requests.sqlite3").resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT provider,status,elapsed_ms,usage FROM attempts"
        ).fetchall()
    report = {}
    for provider in sorted({row[0] for row in rows}):
        attempts = [row for row in rows if row[0] == provider]
        successful_attempts = [row for row in attempts if row[1] == "ok"]
        elapsed_times = [row[2] for row in successful_attempts if row[2] is not None]
        usage_records = [
            (json.loads(row[3]) if row[3] else None) or {} for row in successful_attempts
        ]
        report[provider] = {
            "attempts": len(attempts),
            "successful_requests": len(successful_attempts),
            "timed_successes": len(elapsed_times),
            "median_successful_request_ms": median(elapsed_times) if elapsed_times else None,
            "reported_input_tokens": sum(
                int(row.get("input_tokens", row.get("prompt_tokens", 0)) or 0)
                for row in usage_records
            ),
            "reported_output_tokens": sum(
                int(row.get("output_tokens", row.get("completion_tokens", 0)) or 0)
                for row in usage_records
            ),
        }
    return report


def live(mode, output_folder, request_budget):
    """Run the experiment with real API calls and save the report."""
    cv_texts, jobs, reference, cohorts = live_inputs(mode)
    plan = {
        "mode": mode,
        "design": "boundary-v1",
        "pair_cap": CAP,
        "policies": list(POLICIES),
        "model_reference": MODEL,
        "role_sizes": {role: len(reference_scores) for role, reference_scores in reference.items()},
        "input_digest": identifier(
            cv_texts, {role: job.model_dump() for role, job in jobs.items()}, reference, cohorts
        ),
    }
    path = output_folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Experiment inputs changed. Use a fresh output directory.")
    write(path, plan)
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        provider: config.get(f"CANDIDATE_RANKING_{provider.upper()}_API_KEY")
        for provider in ("jev", "deepseek")
    }
    if not keys["jev"] or (mode == "heldout" and not keys["deepseek"]):
        raise ValueError("Required model credentials are missing.")
    journal = RequestJournal(output_folder, MODEL, request_budget, keys)
    rows_by_repeat = [{}, {}]
    turnover = {}
    reference_detail = {}
    try:
        for role, job in jobs.items():
            candidate_ids = sorted(reference[role])
            reference_scores = reference[role]
            questions = make_questions(job)
            lexical = {
                candidate_id: sum(
                    mentions(cv_texts[candidate_id], criterion.label)
                    for criterion in job.evaluation_criteria
                )
                for candidate_id in candidate_ids
            }
            labels = None
            if mode == "heldout":
                labels = {
                    candidate_id: deepseek_labels(
                        journal, role, job, cv_texts[candidate_id], candidate_id
                    )
                    for candidate_id in candidate_ids
                }
                reference_scores = {
                    candidate_id: mean(WEIGHTS[label] for label in row)
                    for candidate_id, row in labels.items()
                }
                deepseek_answers = {
                    candidate_id: llm_assessment(
                        journal,
                        job,
                        cv_texts[candidate_id],
                        ("boundary-heldout-soft", role, candidate_id),
                    )
                    for candidate_id in candidate_ids
                }
                lists = listwise(
                    journal,
                    job,
                    {candidate_id: cv_texts[candidate_id] for candidate_id in candidate_ids},
                    ("boundary-heldout-listwise", role),
                )
                question_keys = [question.key for question in questions]
                reference_detail[role] = {
                    "positive_reference_scores": sum(
                        score > 0 for score in reference_scores.values()
                    ),
                    "zero_reference_scores": sum(score == 0 for score in reference_scores.values()),
                    "criterion_judgments": len(candidate_ids) * len(questions),
                    "deepseek_reference_calls": len(candidate_ids),
                    "deepseek_soft_calls": len(candidate_ids),
                    "deepseek_listwise_calls": len(lists["lists"]),
                    "deepseek_soft_brier": criterion_brier(deepseek_answers, labels, question_keys),
                    "jev_brier_by_repeat": [],
                }
            top_fives = []
            for repeat, saved in enumerate(cohorts[role]):
                if saved is None:
                    answers = {
                        candidate_id: journal.jev(
                            cv_texts[candidate_id],
                            questions,
                            ("boundary-heldout-assess", role, repeat, candidate_id),
                        )
                        for candidate_id in candidate_ids
                    }
                    base_scores = aggregate_scores(answers)
                else:
                    answers, base_scores = saved["assessment"], saved["score"]
                if set(answers) != set(candidate_ids) or set(base_scores) != set(candidate_ids):
                    raise ValueError(
                        f"The assessment pool differs from the reference pool for {role}."
                    )
                variance = {
                    candidate_id: mean_strength_variance(
                        answer["probabilities"] for answer in answers[candidate_id].values()
                    )
                    for candidate_id in candidate_ids
                }

                def fetch(pairs):
                    """Return the chance that the first candidate of each pair wins."""
                    probabilities = {}
                    for pair in pairs:
                        left, right = pair_order(role, pair, repeat)
                        state, question = pair_request(job, cv_texts[left], cv_texts[right])
                        answer = journal.jev(
                            state, [question], ("boundary", role, repeat, left, right)
                        )["stronger_fit"]
                        probabilities[pair] = answer["probabilities"][
                            "A" if pair[0] == left else "B"
                        ]
                    return probabilities

                methods, calls, selected = evaluate(base_scores, variance, role, fetch)
                methods.update(
                    hard={
                        candidate_id: mean(
                            WEIGHTS[answer["label"]] for answer in answers[candidate_id].values()
                        )
                        for candidate_id in candidate_ids
                    },
                    lexical=lexical,
                )
                calls.update(hard=0, lexical=0)
                if labels is not None:
                    methods["deepseek_expected"] = aggregate_scores(deepseek_answers)
                    methods["deepseek_listwise"] = lists["relevance"]
                    calls["deepseek_expected"] = 0
                    calls["deepseek_listwise"] = 0
                    reference_detail[role]["jev_brier_by_repeat"].append(
                        criterion_brier(answers, labels, question_keys)
                    )
                top_fives.append({name: ranking(scores)[:5] for name, scores in methods.items()})
                rows_by_repeat[repeat][role] = role_report(
                    methods, calls, reference_scores, selected
                )
            turnover[role] = {
                method: len(set(top) - set(top_fives[1][method]))
                for method, top in top_fives[0].items()
            }
            print(f"Boundary experiment completed for {role}.", flush=True)
        elapsed = journal.db.execute(
            "SELECT provider,elapsed_ms FROM attempts WHERE status='ok' AND elapsed_ms IS NOT NULL"
        ).fetchall()
    finally:
        journal.close()
    report = {
        "plan": plan,
        "roles_by_repeat": rows_by_repeat,
        "macro_by_repeat": [macro(rows) for rows in rows_by_repeat],
        "top_five_turnover": turnover,
        "journal": journal_summary(output_folder),
        "reference_detail": reference_detail,
        "median_successful_request_ms": {
            provider_name: median(
                milliseconds for provider, milliseconds in elapsed if provider == provider_name
            )
            for provider_name in sorted({provider for provider, _ in elapsed})
        },
    }
    write(output_folder / "summary.json", report)


def main():
    """Read the options and run the chosen mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("archive", "fresh", "heldout", "export"))
    parser.add_argument("--request-budget", type=int, default=280)
    args = parser.parse_args()
    if args.request_budget < 1:
        parser.error("The request budget must be positive.")
    if args.mode == "archive":
        write(RUNS / "boundary_archive/summary.json", archive())
    elif args.mode == "export":
        output = {
            mode: read(RUNS / f"boundary_{mode}" / "summary.json")
            for mode in ("archive", "fresh", "heldout")
        }
        for mode in ("fresh", "heldout"):
            output[mode]["request_profiles"] = request_profiles(RUNS / f"boundary_{mode}")
        write(REPORT, output)
    else:
        live(args.mode, RUNS / f"boundary_{args.mode}", args.request_budget)


if __name__ == "__main__":
    main()
