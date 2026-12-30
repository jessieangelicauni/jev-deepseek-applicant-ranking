"""Run the controlled reviewer experiments with per-request checkpoints."""

import argparse
import itertools
import json
import math
import os
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import requests
from scipy.optimize import minimize
from scipy.special import logsumexp

from common import ROOT
from assessment import WEIGHTS, make_questions, mentions
from embedding import embed_phrases, embed_queries, phrases
from extraction import _JOB_SYSTEM
from jev_client import JEV_MODEL_ID, _ENDPOINT, build_request
from models import JobRubric, JevQuestion
from ranking import TIE_GAP, group_ties, keep_inside_cluster, pair_order, pair_request
from review_protocol import (
    FIT,
    checked_rubrics,
    heldout_pairs,
    identifier,
    read,
    tasks_for_pairs,
    write,
)

DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"


def probability_vector(data, keys):
    """Check that the chances have the right names and add up to 1."""
    if not isinstance(data, dict) or set(data) != set(keys):
        raise ValueError("Probability labels do not match the question.")
    if not all(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
        for value in data.values()
    ) or not math.isclose(sum(data.values()), 1, abs_tol=1e-5):
        raise ValueError("Invalid probability distribution.")
    return data


def jev_answers(data, questions):
    """Check Jev's reply and return a label and chances for each question."""
    if set(data["answers"]) != {question.key for question in questions}:
        raise ValueError("Incomplete Jev response.")
    output = {}
    for question in questions:
        answer = data["answers"][question.key]
        if answer["type"] != "choice" or answer["choice"] not in question.criteria:
            raise ValueError("Invalid Jev choice.")
        probabilities = probability_vector(answer["probabilities"], question.criteria)
        if probabilities[answer["choice"]] < max(probabilities.values()) - 1e-8:
            raise ValueError("Jev selection does not maximize the option probability.")
        output[question.key] = {"label": answer["choice"], "probabilities": probabilities}
    return output


class RequestJournal:
    """Send requests and save every attempt, so finished work is never sent twice."""

    def __init__(self, directory, model, budget, keys, jev_model=JEV_MODEL_ID):
        """Open the journal file and remember the models, budget, and keys."""
        directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory / "requests.sqlite3")
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            task TEXT, attempt INTEGER, provider TEXT, requested_model TEXT,
            resolved_model TEXT, response_id TEXT, fingerprint TEXT, recorded_at TEXT,
            status TEXT, error TEXT, result TEXT, usage TEXT, PRIMARY KEY(task, attempt))""")
        if "elapsed_ms" not in {
            column[1] for column in self.db.execute("PRAGMA table_info(attempts)")
        }:
            self.db.execute("ALTER TABLE attempts ADD COLUMN elapsed_ms REAL")
        self.db.commit()
        self.session = requests.Session()
        self.model = model
        self.jev_model = jev_model
        self.remaining = budget
        self.keys = keys

    def close(self):
        """Close the connection and the journal file."""
        self.session.close()
        self.db.close()

    def call(self, provider, payload, tag, validate):
        """Send one request, with up to three tries. Reuse the saved answer if there is one."""
        task = identifier(provider, tag, payload)
        record = self.db.execute(
            "SELECT result FROM attempts WHERE task=? AND status='ok'", (task,)
        ).fetchone()
        if record:
            return json.loads(record[0])
        next_attempt = self.db.execute(
            "SELECT COALESCE(MAX(attempt), 0)+1 FROM attempts WHERE task=?", (task,)
        ).fetchone()[0]
        if next_attempt > 3:
            raise RuntimeError(
                f"Three failed attempts for {provider} task {task}; see the request journal."
            )
        url = {"jev": _ENDPOINT, "deepseek": DEEPSEEK_ENDPOINT}[provider]
        for attempt in range(next_attempt, 4):
            if self.remaining == 0:
                raise RuntimeError("Request budget reached. Completed tasks are checkpointed.")
            self.remaining -= 1
            started_at = datetime.now(timezone.utc).isoformat()
            with self.db:
                self.db.execute(
                    """INSERT INTO attempts (task,attempt,provider,requested_model,resolved_model,
                    response_id,fingerprint,recorded_at,status,error,result,usage) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        task,
                        attempt,
                        provider,
                        payload["model"],
                        None,
                        None,
                        None,
                        started_at,
                        "started",
                        None,
                        None,
                        None,
                    ),
                )
            response_data = {}
            started = perf_counter()
            try:
                headers = {"Authorization": f"Bearer {self.keys[provider]}"}
                response = self.session.post(url, json=payload, timeout=60, headers=headers)
                response.raise_for_status()
                response_data = response.json()
                if not isinstance(response_data, dict):
                    raise ValueError("Expected an API JSON object.")
                result = validate(response_data)
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
                OverflowError,
            ) as error:
                http_status = (
                    error.response.status_code if isinstance(error, requests.HTTPError) else None
                )
                reason = f"HTTP {http_status}" if http_status else type(error).__name__
                response_data = response_data if isinstance(response_data, dict) else {}
                status, result = "failed", None
            else:
                status, reason = "ok", None
            with self.db:
                self.db.execute(
                    """UPDATE attempts SET resolved_model=?,response_id=?,fingerprint=?,
                    status=?,error=?,result=?,usage=?,elapsed_ms=? WHERE task=? AND attempt=?""",
                    (
                        response_data.get("model"),
                        response_data.get("id"),
                        response_data.get("system_fingerprint"),
                        status,
                        reason,
                        json.dumps(result, ensure_ascii=False),
                        json.dumps(response_data.get("usage")),
                        (perf_counter() - started) * 1000,
                        task,
                        attempt,
                    ),
                )
            if status == "ok":
                return result
            if http_status in (400, 401, 402, 403, 404, 429):
                raise RuntimeError(
                    f"{provider} returned {reason}; request logged, stopping this invocation."
                )
        raise RuntimeError(
            f"Three failed attempts for {provider} task {task}; see the request journal."
        )

    def jev(self, state, questions, tag):
        """Ask Jev some questions about one text."""
        payload = {**build_request(state, questions), "model": self.jev_model}
        return self.call("jev", payload, tag, lambda data: jev_answers(data, questions))

    def chat(self, system_message, user_message, tag, validate, temperature=0):
        """Ask DeepSeek for a JSON answer."""
        payload = {
            "model": self.model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
        }
        return self.call(
            "deepseek",
            payload,
            tag,
            lambda response_data: validate(
                json.loads(response_data["choices"][0]["message"]["content"])
            ),
        )


def llm_assessment(journal, job, cv_text, tag):
    """Ask DeepSeek for the label chances of every skill in one CV."""
    from llm_baseline import build_prompt

    labels = list(WEIGHTS)
    expected = {question.key for question in make_questions(job)}

    def validate(data):
        """Check that the answer is complete before using it."""
        answers = data["answers"]
        if set(answers) != expected:
            raise ValueError("Incomplete autoregressive response.")
        valid = {
            key: probability_vector(probabilities, labels) for key, probabilities in answers.items()
        }
        return {
            key: {
                "label": max(labels, key=probabilities.__getitem__),
                "probabilities": probabilities,
            }
            for key, probabilities in valid.items()
        }

    prompt = (
        "Score each criterion using only the provided CV evidence. Ignore identity and formatting. "
        'Return JSON {"answers":{"criterion_0_evidence_strength":{"none":0.2,"partial":0.3,"strong":0.5}}}. '
        "Keys follow the criterion order starting at zero. Supply normalized probabilities for every criterion."
    )
    return journal.chat(prompt, build_prompt(job, cv_text), tag, validate)


def listwise_batches(candidate_ids, tag):
    """Split the candidates into small groups that share some members."""
    candidate_ids = sorted(candidate_ids)
    chunks = []
    # Each pass covers the pool. Shared applicants between adjacent queries connect the fitted ranking.
    for pass_index in range(2):
        ordered = candidate_ids.copy()
        random.Random(identifier(tag, pass_index)).shuffle(ordered)
        chunks.extend(ordered[start : start + 6] for start in range(0, len(ordered) - 1, 5))
    return chunks


def listwise(journal, job, cv_texts, tag):
    """Ask DeepSeek to rank small groups, then join them into one ranking."""
    rubric = [criterion.model_dump() for criterion in job.evaluation_criteria]
    candidate_ids = sorted(cv_texts)
    if len(candidate_ids) < 2:
        return {"relevance": dict.fromkeys(candidate_ids, 0.0), "lists": []}
    rankings = []
    for index, batch in enumerate(listwise_batches(candidate_ids, tag)):
        state = json.dumps(
            {
                "posting": job.raw_text,
                "rubric": rubric,
                "applicants": [
                    {"id": candidate_id, "cv": cv_texts[candidate_id]} for candidate_id in batch
                ],
            },
            ensure_ascii=False,
        )

        def validate(data):
            """Check that the answer is complete before using it."""
            ranked = data["ranking"]
            if (
                not isinstance(ranked, list)
                or len(ranked) != len(batch)
                or set(ranked) != set(batch)
            ):
                raise ValueError("Listwise output must rank every supplied applicant once.")
            return ranked

        rankings.append(
            journal.chat(
                'Rank applicants by the rubric and CV evidence. Return JSON {"ranking":["best_id", "..."]}.',
                state,
                (*tag, index),
                validate,
            )
        )
    positions = {candidate_id: position for position, candidate_id in enumerate(candidate_ids)}
    remaining_groups = [
        np.array([positions[candidate_id] for candidate_id in ranked_ids[start:]])
        for ranked_ids in rankings
        for start in range(len(ranked_ids) - 1)
    ]

    def objective(values):
        """Measure how badly the scores explain the rankings, and which way to improve them."""
        loss = 0.01 * (values @ values)
        gradient = 0.02 * values.copy()
        for remaining in remaining_groups:
            logits = values[remaining]
            normalizer = logsumexp(logits)
            loss += normalizer - logits[0]
            gradient[remaining] += np.exp(logits - normalizer)
            gradient[remaining[0]] -= 1
        return loss, gradient

    fitted = minimize(objective, np.zeros(len(candidate_ids)), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Listwise score fit failed: {fitted.message}")
    return {"relevance": dict(zip(candidate_ids, fitted.x.tolist())), "lists": rankings}


def pair_prompt(job, left, right):
    """Write the question that compares two CVs."""
    state = json.dumps(
        {
            "posting": job.raw_text,
            "rubric": [criterion.model_dump() for criterion in job.evaluation_criteria],
            "left_cv": left,
            "right_cv": right,
        },
        ensure_ascii=False,
    )
    question = JevQuestion(
        key="fit",
        kind="choice",
        instructions=FIT,
        criteria={
            "left": "Left applicant is a stronger fit",
            "right": "Right applicant is a stronger fit",
            "tie": "Equal fit",
        },
    )
    return state, question


ARCHIVED_PAIR_SCENARIOS = ("pair-archived-overall", "pair-archived-rubric")
PAIR_SCENARIOS = ("pair", *ARCHIVED_PAIR_SCENARIOS)


def controlled_pairs(journal, jobs, cv_texts, pairs_by_role, repeats, overall=False):
    """Ask Jev about each pair in both orders, several times."""
    records = []
    for role, pairs in pairs_by_role.items():
        job = jobs[role]
        for pair in pairs:
            schedule = list(itertools.product(range(2), range(repeats)))
            random.Random(identifier(role, pair)).shuffle(schedule)
            for order, repeat in schedule:
                left, right = (pair, pair[::-1])[order]
                build_prompt = pair_request if overall else pair_prompt
                state, question = build_prompt(job, cv_texts[left], cv_texts[right])
                tag = ("controlled", role, *pair, order, repeat)
                answer = journal.jev(state, [question], tag)[question.key]
                if overall:
                    positions = {"A": "left", "B": "right"}
                    answer = {
                        "label": positions[answer["label"]],
                        "probabilities": {
                            positions[option]: probability
                            for option, probability in answer["probabilities"].items()
                        },
                    }
                records.append(
                    {
                        "role": role,
                        "pair": pair,
                        "left": left,
                        "right": right,
                        "order": order,
                        "repeat": repeat,
                        **answer,
                    }
                )
    return records


def pair_reliability(records):
    """Measure how often Jev repeats the same choice."""
    if not records:
        raise ValueError("There are no completed controlled pairs.")
    by_pair = defaultdict(lambda: defaultdict(list))
    for record in records:
        label = record["label"]
        by_pair[record["role"], tuple(record["pair"])][record["order"]].append(
            label if label == "tie" else record[label]
        )
    counts = defaultdict(list)
    for (_, pair), orders in by_pair.items():
        for kind, pairs in (
            (
                "same",
                itertools.chain.from_iterable(
                    itertools.combinations(winners, 2) for winners in orders.values()
                ),
            ),
            ("swapped", itertools.product(orders[0], orders[1])),
        ):
            successes = total = 0
            for first_winner, second_winner in pairs:
                successes += first_winner == second_winner
                total += 1
            if total:
                counts[kind].append((*pair, successes, total))
    candidate_ids = sorted({candidate_id for _, pair in by_pair for candidate_id in pair})
    positions = {candidate_id: position for position, candidate_id in enumerate(candidate_ids)}
    sampled_weights = np.random.default_rng(2026).multinomial(
        len(candidate_ids), np.full(len(candidate_ids), 1 / len(candidate_ids)), size=2000
    )
    output = {}
    drawn_rates = {}
    for kind, pair_counts in counts.items():
        first, second, successes, totals = zip(*pair_counts)
        weights = (
            sampled_weights[:, [positions[candidate_id] for candidate_id in first]]
            * sampled_weights[:, [positions[candidate_id] for candidate_id in second]]
        )
        denominator = weights @ np.array(totals)
        valid = denominator > 0
        rates = (weights[valid] @ np.array(successes)) / denominator[valid]
        drawn_rates[kind] = np.full(len(sampled_weights), np.nan)
        drawn_rates[kind][valid] = rates
        output[kind] = {
            "n": sum(totals),
            "agreement": sum(successes) / sum(totals),
            "agreement_cv_bootstrap_ci95": np.percentile(rates, [2.5, 97.5]).tolist(),
        }
    if "same" in output and "swapped" in output:
        rate_differences = drawn_rates["same"] - drawn_rates["swapped"]
        output["same_minus_swapped"] = {
            "agreement_difference": output["same"]["agreement"] - output["swapped"]["agreement"],
            "agreement_cv_bootstrap_ci95": np.nanpercentile(rate_differences, [2.5, 97.5]).tolist(),
        }
    return output


def gate_scores(job, cv_texts):
    """Score how well each CV matches every skill in the rubric."""
    labels = [criterion.label for criterion in job.evaluation_criteria]
    label_vectors = embed_queries(labels)
    results = {}
    for candidate_id, cv_text in cv_texts.items():
        terms = sorted(phrases(cv_text))
        similarities = (
            (label_vectors @ embed_phrases(terms).T).max(axis=1)
            if terms
            else np.full(len(labels), -1.0)
        )
        results[candidate_id] = [
            1.0 if mentions(cv_text, label) else float(similarities[position])
            for position, label in enumerate(labels)
        ]
    return results


def pools_at_thresholds(skill_scores, thresholds, min_skills=5):
    """For each threshold, list the CVs that match enough skills."""
    return {
        str(threshold): [
            candidate_id
            for candidate_id, scores in skill_scores.items()
            if sum(score >= threshold for score in scores) >= min(min_skills, len(scores))
        ]
        for threshold in thresholds
    }


def aggregate_scores(answers):
    """Turn the label chances of each CV into one score."""
    return {
        candidate: sum(
            sum(
                WEIGHTS[label] * probability
                for label, probability in answer["probabilities"].items()
            )
            for answer in questions.values()
        )
        / len(questions)
        for candidate, questions in answers.items()
    }


def tournament(journal, job, cv_texts, base_scores, tag, repeat):
    """Compare candidates with close scores and adjust their order."""
    clusters = group_ties(base_scores, TIE_GAP)
    adjusted = base_scores.copy()
    for cluster in clusters:
        credit = dict.fromkeys(cluster, 0.0)
        for pair in itertools.combinations(cluster, 2):
            left, right = pair_order(job.id, pair, repeat)
            state, question = pair_request(job, cv_texts[left], cv_texts[right])
            answer = journal.jev(state, [question], (*tag, left, right))["stronger_fit"][
                "probabilities"
            ]
            credit[left] += answer["A"]
            credit[right] += answer["B"]
        lowest_credit, highest_credit = min(credit.values()), max(credit.values())
        if highest_credit != lowest_credit:
            for candidate in cluster:
                adjusted[candidate] += (
                    TIE_GAP
                    / 2
                    * ((credit[candidate] - lowest_credit) / (highest_credit - lowest_credit) - 0.5)
                )
    return keep_inside_cluster(clusters, base_scores, adjusted)


def run(args):
    """Prepare the inputs, run the chosen experiment, and save the results."""
    from dotenv import dotenv_values
    from llm_baseline import load_cached_rubric
    from pipeline import load_candidates, load_job_profiles

    cv_texts = {
        candidate.id: candidate.raw_text for candidate in load_candidates(args.dataset_root / "cv")
    }
    postings = {job.id: job for job in load_job_profiles(args.dataset_root / "job-profile")}
    dataset_digest = identifier(cv_texts, {role: job.raw_text for role, job in postings.items()})
    all_roles = list(postings)
    frozen_dataset = args.dataset_root.resolve() == ROOT
    if args.roles:
        absent = set(args.roles) - postings.keys()
        if absent:
            raise ValueError(f"Unknown roles: {sorted(absent)}")
        postings = {role: postings[role] for role in args.roles}
    if not postings or len(cv_texts) < 5:
        raise ValueError("Select at least one role and five CVs.")
    if args.checked_rubrics:
        rubric_data = checked_rubrics(args.checked_rubrics, all_roles)
        jobs = {
            role: job.model_copy(
                update={
                    "evaluation_criteria": JobRubric(
                        reasoning="Independently checked rubric",
                        evaluation_criteria=rubric_data[role],
                    ).evaluation_criteria
                }
            )
            for role, job in postings.items()
        }
    elif (
        args.scenario in ("gate", "reassess-archived", *ARCHIVED_PAIR_SCENARIOS) and frozen_dataset
    ):
        jobs = {role: load_cached_rubric(role) for role in postings}
    else:
        raise ValueError("Provide independently checked rubrics for this scenario.")
    if args.scenario == "gate":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        results = {}
        for role, job in jobs.items():
            pools = pools_at_thresholds(gate_scores(job, cv_texts), args.thresholds)
            archived = ROOT / "runs/run-t067-r3" / role / "ranking.json"
            archived_ids = (
                {row["candidate_id"] for row in read(archived)["rankings"]}
                if frozen_dataset
                else set()
            )
            results[role] = {
                "n_cvs": len(cv_texts),
                "thresholds": {
                    threshold: {
                        "included": len(candidate_ids),
                        "gained_vs_archived": sorted(set(candidate_ids) - archived_ids)
                        if archived_ids
                        else [],
                        "lost_vs_archived": sorted(archived_ids - set(candidate_ids)),
                        "pool": candidate_ids,
                    }
                    for threshold, candidate_ids in pools.items()
                },
            }
            print(f"Gate audit completed for {role}.", flush=True)
        write(
            args.out / "gate_sweep.json",
            {
                "dataset_digest": dataset_digest,
                "encoder": "nomic-ai/nomic-embed-text-v1.5",
                "encoder_revision": os.getenv("CANDIDATE_RANKING_NOMIC_REVISION"),
                "roles": results,
            },
        )
        return
    pairs_by_role = (
        tasks_for_pairs(ROOT / "runs/run-t067-r3", args.pair_count, args.seed)
        if frozen_dataset
        else heldout_pairs(rubric_data, cv_texts, args.pair_count, args.seed)
    )
    pairs_by_role = {
        role: [pair for pair in pairs if set(pair) <= cv_texts.keys()]
        for role, pairs in pairs_by_role.items()
        if role in jobs
    }
    plan = {
        "scenario": args.scenario,
        "roles": sorted(jobs),
        "cv_count": len(cv_texts),
        "controlled_pairs": sum(map(len, pairs_by_role.values())),
        "order_repeats": args.repeats,
        "thresholds": args.thresholds,
        "jev": args.jev_model,
        "deepseek": args.deepseek_model,
        "dataset_digest": dataset_digest,
        "encoder_revision": os.getenv("CANDIDATE_RANKING_NOMIC_REVISION"),
        "input_digest": identifier(
            cv_texts, {role: job.model_dump() for role, job in jobs.items()}, pairs_by_role
        ),
    }
    if args.scenario == "reassess-archived":
        archived_pools = {
            role: sorted(
                row["candidate_id"]
                for row in read(ROOT / "runs/run-t067-r3" / role / "ranking.json")["rankings"]
            )
            for role in jobs
        }
        plan["archived_pool_digest"] = identifier(archived_pools)
        plan["planned_jev_calls_excluding_retries"] = args.repeats * sum(
            map(len, archived_pools.values())
        )
    if args.scenario in PAIR_SCENARIOS and not any(pairs_by_role.values()):
        raise ValueError(
            "The controlled-order experiment requires historical pairs in the selected dataset."
        )
    if not args.execute:
        if args.scenario in PAIR_SCENARIOS:
            plan["planned_jev_calls_excluding_retries"] = (
                2 * args.repeats * sum(map(len, pairs_by_role.values()))
            )
        print(json.dumps(plan, indent=2))
        return
    plan_path = args.out / "plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Experiment design changed. Use a new output directory.")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        provider: config.get(f"CANDIDATE_RANKING_{provider.upper()}_API_KEY")
        for provider in ("jev", "deepseek")
    }
    required = (
        ("jev",)
        if args.scenario in (*PAIR_SCENARIOS, "fixed", "reassess-archived")
        else ("jev", "deepseek")
    )
    if any(not keys[provider] for provider in required):
        raise ValueError("Required model credentials are missing.")
    write(plan_path, plan)
    journal = RequestJournal(
        args.out, args.deepseek_model, args.request_budget, keys, args.jev_model
    )
    try:
        if args.scenario in PAIR_SCENARIOS:
            records = controlled_pairs(
                journal,
                jobs,
                cv_texts,
                pairs_by_role,
                args.repeats,
                overall=args.scenario == "pair-archived-overall",
            )
            write(
                args.out / "pairs.json",
                {"records": records, "repeatability": pair_reliability(records)},
            )
            return
        if args.scenario == "reassess-archived":
            for role, job in jobs.items():
                for repeat in range(args.repeats):
                    path = args.out / "roles" / role / f"{repeat}.json"
                    if path.exists():
                        continue
                    questions = make_questions(job)
                    answers = {
                        candidate_id: journal.jev(
                            cv_texts[candidate_id],
                            questions,
                            ("reassessment", role, repeat, candidate_id),
                        )
                        for candidate_id in archived_pools[role]
                    }
                    write(path, {"assessment": answers, "score": aggregate_scores(answers)})
                print(f"Reassessment completed for {role}.", flush=True)
            return
        for role, checked_job in jobs.items():
            role_dir = args.out / "roles" / role
            if all((role_dir / f"{repeat}.json").exists() for repeat in range(args.repeats)):
                continue
            fixed_gate = (
                gate_scores(checked_job, cv_texts) if args.scenario != "refreshed" else None
            )
            for repeat in range(args.repeats):
                path = role_dir / f"{repeat}.json"
                if path.exists():
                    continue
                tag = (args.scenario, role, repeat)
                job = checked_job
                if args.scenario == "refreshed":
                    rubric = journal.chat(
                        _JOB_SYSTEM,
                        f"Job Posting:\n{checked_job.raw_text}",
                        (*tag, "rubric"),
                        lambda answer: JobRubric.model_validate(answer).model_dump(),
                    )
                    job = checked_job.model_copy(
                        update={
                            "evaluation_criteria": JobRubric.model_validate(
                                rubric
                            ).evaluation_criteria
                        }
                    )
                    if not job.evaluation_criteria:
                        raise ValueError(f"Empty extracted rubric for {role}.")
                skill_scores = fixed_gate if fixed_gate is not None else gate_scores(job, cv_texts)
                pools = pools_at_thresholds(skill_scores, args.thresholds)
                candidates = sorted(set().union(*map(set, pools.values())))
                if args.scenario == "compare":
                    candidates = sorted(cv_texts)
                jev_answers = {
                    candidate_id: journal.jev(
                        cv_texts[candidate_id], make_questions(job), (*tag, "assess", candidate_id)
                    )
                    for candidate_id in candidates
                }
                jev_scores = aggregate_scores(jev_answers)
                comparators = {}
                if args.scenario == "compare":
                    deepseek_answers = {
                        candidate_id: llm_assessment(
                            journal,
                            job,
                            cv_texts[candidate_id],
                            (*tag, "autoregressive", candidate_id),
                        )
                        for candidate_id in candidates
                    }
                    comparators = {
                        "autoregressive_probabilities": deepseek_answers,
                        "autoregressive": aggregate_scores(deepseek_answers),
                        "lexical": {
                            candidate_id: sum(
                                mentions(cv_texts[candidate_id], criterion.label)
                                for criterion in job.evaluation_criteria
                            )
                            for candidate_id in candidates
                        },
                    }
                    comparators["listwise_by_threshold"] = {
                        threshold: listwise(
                            journal,
                            job,
                            {
                                candidate_id: cv_texts[candidate_id]
                                for candidate_id in candidate_ids
                            },
                            (*tag, "listwise", threshold),
                        )
                        for threshold, candidate_ids in pools.items()
                        if candidate_ids
                    }
                by_threshold = {
                    threshold: {
                        candidate_id: jev_scores[candidate_id] for candidate_id in candidate_ids
                    }
                    for threshold, candidate_ids in pools.items()
                }
                adjusted = {
                    threshold: tournament(
                        journal, job, cv_texts, base_scores, (*tag, "tournament"), repeat
                    )
                    for threshold, base_scores in by_threshold.items()
                }
                write(
                    path,
                    {
                        "rubric": [criterion.model_dump() for criterion in job.evaluation_criteria],
                        "assessment": jev_answers,
                        "score": jev_scores,
                        "pools": pools,
                        "clusters": {
                            threshold: group_ties(base_scores, TIE_GAP)
                            for threshold, base_scores in by_threshold.items()
                        },
                        "tournament": adjusted,
                        "comparators": comparators,
                    },
                )
    finally:
        journal.close()


def main():
    """Read and check the options, then run the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario",
        choices=("gate", *PAIR_SCENARIOS, "reassess-archived", "compare", "fixed", "refreshed"),
    )
    parser.add_argument("--checked-rubrics", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--roles", nargs="+")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.64, 0.67, 0.70])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pair-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--request-budget", type=int, default=100)
    parser.add_argument("--jev-model", default=JEV_MODEL_ID)
    parser.add_argument("--deepseek-model", default="deepseek-flash")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (
        args.repeats < 2
        or args.pair_count < 1
        or args.request_budget < 1
        or not all(math.isfinite(threshold) and 0 < threshold <= 1 for threshold in args.thresholds)
    ):
        parser.error(
            "Require at least two repeats, positive pair/request budgets, and thresholds in (0, 1]."
        )
    run(args)


if __name__ == "__main__":
    main()
