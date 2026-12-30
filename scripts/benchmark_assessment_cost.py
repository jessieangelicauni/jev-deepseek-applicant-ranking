"""Measure sequential matched Jev and DeepSeek assessment latency and estimate token charges."""

import argparse
import json
import os
import random
from collections import defaultdict
from statistics import median

import numpy as np
from dotenv import dotenv_values

from analyze import read_scores_csv
from common import ROOT
from assessment import make_questions
from llm_baseline import load_cached_rubric
from pipeline import load_candidates
from review_protocol import identifier, read, write
from run_full_model_comparison import MODEL, REFERENCE
from run_local_review_pilot import criterion_baseline
from run_review_experiments import JEV_MODEL_ID, RequestJournal

RUN = ROOT / "results/reviewer_runs/assessment_cost_benchmark"
REPORT = ROOT / "results/reviewer_protocol/assessment_cost_benchmark.json"
SEED = 20261217
PROVIDERS = ("jev", "deepseek")
RATE_CARD = {
    "verified_on": "2026-12-17",
    "currency": "USD",
    "tokens_per_unit": 1_000_000,
    "jev": {"input": 0.042, "output": 0.0, "source": "https://docs.typesafe.ai/models"},
    "deepseek": {
        "off_peak": {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.60},
        "peak": {"cache_hit": 0.006, "cache_miss": 0.30, "output": 1.20},
        "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    },
}


class TimedJournal(RequestJournal):
    """A request journal that also reports time and token use."""

    def call(self, provider, payload, tag, validate):
        """Remember which task is running, then send the request."""
        self.task = identifier(provider, tag, payload)
        return super().call(provider, payload, tag, validate)

    def completed_attempts(self, provider):
        """List all attempts for the last task with their time and tokens."""
        attempts = []
        rows = self.db.execute(
            """SELECT status, resolved_model, recorded_at, elapsed_ms, usage FROM attempts
                                  WHERE task = ? ORDER BY attempt""",
            (self.task,),
        )
        for status, model, timestamp, elapsed, serialized in rows:
            usage = json.loads(serialized) if serialized else None
            if status == "ok" and (elapsed is None or not usage):
                raise ValueError(
                    f"Successful {provider} request lacks elapsed time or token usage."
                )
            attempts.append(
                {
                    "status": status,
                    "returned_model": model,
                    "utc": timestamp,
                    "elapsed_ms": elapsed,
                    "tokens": token_counts(provider, usage) if usage else None,
                }
            )
        if sum(record["status"] == "ok" for record in attempts) != 1:
            raise ValueError(f"Expected one successful response per {provider} task.")
        return attempts


def token_counts(provider, usage):
    """Give both providers' token counts the same names."""
    if provider == "jev":
        return {"input": usage["input_tokens"], "output": usage["output_tokens"]}
    cache_hits = usage["prompt_cache_hit_tokens"]
    cache_misses = usage["prompt_cache_miss_tokens"]
    if cache_hits + cache_misses != usage["prompt_tokens"]:
        raise ValueError("DeepSeek cache counts do not sum to prompt tokens.")
    return {
        "input": usage["prompt_tokens"],
        "cache_hit": cache_hits,
        "cache_miss": cache_misses,
        "output": usage["completion_tokens"],
    }


def provider_summary(records, provider):
    """Summarize the time, tokens, and cost of one provider."""
    attempts = [attempt for row in records for attempt in row[provider]]
    total_times = [sum(attempt["elapsed_ms"] or 0 for attempt in row[provider]) for row in records]
    token_totals = {
        key: sum((attempt["tokens"] or {}).get(key, 0) for attempt in attempts)
        for key in {key for attempt in attempts for key in (attempt["tokens"] or {})}
    }
    prices = (
        {"standard": {"input": RATE_CARD["jev"]["input"], "output": RATE_CARD["jev"]["output"]}}
        if provider == "jev"
        else {
            price_period: RATE_CARD["deepseek"][price_period]
            for price_period in ("off_peak", "peak")
        }
    )
    sample_cost = {
        price_period: sum(token_totals[key] * price for key, price in rates.items())
        / RATE_CARD["tokens_per_unit"]
        for price_period, rates in prices.items()
    }
    summary = {
        "n": len(records),
        "returned_models": sorted(
            {row["returned_model"] for row in attempts if row["status"] == "ok"}
        ),
        "p50_ms": median(total_times),
        "p90_ms": float(np.quantile(total_times, 0.90)),
        "total_attempts": len(attempts),
        "failed_attempts_without_usage": sum(
            row["status"] != "ok" and row["tokens"] is None for row in attempts
        ),
        "tokens": token_totals,
        "sample_cost_usd": sample_cost,
        "cost_usd_per_1000": {
            price_period: period_cost * 1000 / len(records)
            for price_period, period_cost in sample_cost.items()
        },
    }
    if provider == "deepseek":
        summary["input_cache_hit_fraction"] = token_totals["cache_hit"] / token_totals["input"]
        summary["no_cache_cost_usd_per_1000"] = {
            price_period: (
                token_totals["input"] * rates["cache_miss"]
                + token_totals["output"] * rates["output"]
            )
            * 1000
            / (RATE_CARD["tokens_per_unit"] * len(records))
            for price_period, rates in prices.items()
        }
    return summary


def summarize(records):
    """Compare the speed and cost of Jev and DeepSeek."""
    provider_stats = {provider: provider_summary(records, provider) for provider in PROVIDERS}
    differences_by_cv = defaultdict(list)
    for record in records:
        elapsed = {
            provider: sum(attempt["elapsed_ms"] or 0 for attempt in record[provider])
            for provider in PROVIDERS
        }
        differences_by_cv[record["cv_key"]].append(elapsed["deepseek"] - elapsed["jev"])
    clusters = list(differences_by_cv.values())
    random_generator = np.random.default_rng(SEED)
    sampled_medians = [
        median([difference for index in drawn_clusters for difference in clusters[index]])
        for drawn_clusters in random_generator.integers(len(clusters), size=(4000, len(clusters)))
    ]
    return {
        "providers": provider_stats,
        "median_paired_speedup_ms": median(
            difference for group in clusters for difference in group
        ),
        "paired_speedup_ci95_ms": np.quantile(sampled_medians, [0.025, 0.975]).tolist(),
        "p50_ratio_deepseek_over_jev": provider_stats["deepseek"]["p50_ms"]
        / provider_stats["jev"]["p50_ms"],
    }


def main():
    """Pick three CVs per role, time both providers, and save the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--request-budget", type=int, default=85, help="Maximum additional attempts per invocation."
    )
    args = parser.parse_args()
    if args.request_budget < 1:
        parser.error("The request budget must be positive.")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        provider: config.get(f"CANDIDATE_RANKING_{provider.upper()}_API_KEY")
        for provider in PROVIDERS
    }
    if not all(keys.values()):
        raise ValueError("Both provider credentials are required.")
    pools = read_scores_csv(REFERENCE / "llm_baseline.csv")
    cv_texts = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    jobs = {role: load_cached_rubric(role) for role in sorted(pools)}
    random_generator = random.Random(SEED)
    sample = [
        (role, candidate_id)
        for role in jobs
        for candidate_id in random_generator.sample(sorted(pools[role]), 3)
    ]
    random_generator.shuffle(sample)
    warm_role = next(iter(jobs))
    warmup = (
        warm_role,
        min(
            set(pools[warm_role])
            - {candidate_id for role, candidate_id in sample if role == warm_role}
        ),
    )
    plan = {
        "seed": SEED,
        "models": {"jev": JEV_MODEL_ID, "deepseek": MODEL},
        "sample": [list(sampled_pair) for sampled_pair in sample],
        "warmup": list(warmup),
        "digest": identifier(
            [
                (role, cv_texts[candidate_id], jobs[role].model_dump())
                for role, candidate_id in [warmup, *sample]
            ]
        ),
    }
    path = RUN / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The benchmark design changed. Use a new run directory.")
    write(path, plan)
    aliases = {
        candidate_id: f"cv-{number + 1:02d}"
        for number, candidate_id in enumerate(sorted({candidate_id for _, candidate_id in sample}))
    }
    journal = TimedJournal(RUN, MODEL, args.request_budget, keys)
    records = []
    try:
        for index, (role, candidate_id) in enumerate([warmup, *sample]):
            job = jobs[role]
            order = PROVIDERS if index % 2 else PROVIDERS[::-1]
            record = {"role": role, "order": list(order), "cv_key": aliases.get(candidate_id)}
            for provider in order:
                tag = ("assessment-cost", index, role, candidate_id)
                if provider == "jev":
                    journal.jev(cv_texts[candidate_id], make_questions(job), tag)
                else:
                    criterion_baseline(
                        journal,
                        role,
                        [criterion.model_dump() for criterion in job.evaluation_criteria],
                        cv_texts[candidate_id],
                        tag,
                    )
                record[provider] = journal.completed_attempts(provider)
            if index:
                records.append(record)
            if index % 5 == 0:
                print(f"Completed {index} of {len(sample)} measured pairs.", flush=True)
    finally:
        journal.close()
    write(
        REPORT,
        {
            "seed": SEED,
            "roles": len(jobs),
            "rate_card": RATE_CARD,
            **summarize(records),
            "observations": records,
        },
    )


if __name__ == "__main__":
    main()
