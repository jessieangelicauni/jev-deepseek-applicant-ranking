"""Run the small DeepSeek and Jev follow-up experiments."""

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

from dotenv import dotenv_values

from analyze import read_scores_csv
from assessment import mentions
from common import METRICS, ROOT
from extraction import _JOB_SYSTEM
from llm_baseline import load_cached_rubric
from models import EvaluationCriterion, JobProfile, JobRubric
from pipeline import load_candidates
from review_protocol import identifier, read, write
from run_review_experiments import (
    RequestJournal,
    aggregate_scores,
    gate_scores,
    make_questions,
    pools_at_thresholds,
    tournament,
)

RUNS = ROOT / "results/reviewer_runs"
ARCHIVED = ROOT / "runs/run-t067-r3"
ROLES = ("cloud-engineer", "data-analyst")
LABELS = ("none", "partial", "strong")
PROBABILITY_CODES = tuple(
    f"{none_quarters}{partial_quarters}{4 - none_quarters - partial_quarters}"
    for none_quarters in range(5)
    for partial_quarters in range(5 - none_quarters)
)


def structured(journal, system, state, schema, tag, validate, temperature=0.0):
    """Ask DeepSeek for a JSON answer with the given keys."""
    required = ", ".join(schema["required"])
    # JSON mode enforces syntax. Keep validation in Python for shape and domain constraints.
    instruction = (
        f"{system}\nReturn a JSON object with exactly these keys: {required}. "
        "Use the exact requested value types and no extra text."
    )
    return journal.chat(instruction, state, tag, validate, temperature=temperature)


def object_schema(fields):
    """Describe a JSON object that must have exactly these fields."""
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def exact_map(value, keys, allowed):
    """Check that the answer has the right keys and only allowed values."""
    if (
        not isinstance(value, dict)
        or set(value) != set(keys)
        or any(entry not in allowed for entry in value.values())
    ):
        raise ValueError("Unexpected structured result.")
    return value


def criterion_baseline(journal, role, rubric, cv_text, tag):
    """Ask DeepSeek for the label chances of every skill in one CV."""
    keys = [str(position + 1) for position in range(len(rubric))]
    schema = object_schema({key: {"type": "string", "enum": PROBABILITY_CODES} for key in keys})
    state = json.dumps({"cv": cv_text, "criteria": dict(zip(keys, rubric))}, ensure_ascii=False)
    codes = structured(
        journal,
        "Score each skill using only CV evidence and the supplied definitions. "
        "Return three digits for each criterion in the order none, partial, strong. "
        "The digits sum to four and each denotes a probability in quarters. "
        "Use 400 for clearly absent evidence, 040 for a clear partial match, "
        "004 for a clear strong match, and mix digits when uncertain. "
        'Values must be JSON strings, e.g. {"1":"400","2":"022"}.',
        state,
        schema,
        (role, "criterion", tag),
        lambda data: exact_map(data, keys, PROBABILITY_CODES),
    )
    return {
        key: {label: int(digit) / 4 for label, digit in zip(LABELS, code)}
        for key, code in codes.items()
    }


def listwise_baseline(journal, role, rubric, cv_texts, posting, order):
    """Ask DeepSeek to score all candidates together."""
    candidate_ids = list(cv_texts) if order == 0 else list(reversed(cv_texts))
    aliases = {
        f"C{position + 1}": candidate_id for position, candidate_id in enumerate(candidate_ids)
    }
    schema = object_schema(
        {alias: {"type": "integer", "minimum": 0, "maximum": 10} for alias in aliases}
    )
    state = json.dumps(
        {
            "posting": posting,
            "rubric": rubric,
            "applicants": {
                alias: cv_texts[candidate_id] for alias, candidate_id in aliases.items()
            },
        },
        ensure_ascii=False,
    )
    prompt = (
        "Compare the supplied applicants together using this rubric. "
        "Assign each applicant a relative fit score from 0 to 10. Use the full range when justified. "
        "Ignore applicant IDs and presentation order. Return one score for each applicant."
    )
    prompt += (
        ' Return a JSON object keyed directly by IDs, e.g. {"C1":8,"C2":3}. '
        "Every value must be an integer between 0 and 10. Include all applicants."
    )
    answer = structured(
        journal,
        prompt,
        state,
        schema,
        (role, "listwise", order),
        lambda data: exact_map(data, aliases, range(11)),
    )
    return {aliases[alias]: score for alias, score in answer.items()}


def shortlist(scores):
    """Return the five candidates with the highest scores."""
    return sorted(scores, key=lambda candidate_id: (-scores[candidate_id], candidate_id))[:5]


def compare(journal, jobs, cv_texts, output_folder):
    """Compare Jev, DeepSeek, and simple word counting with the reference."""
    reference = read_scores_csv(ROOT / "results/llm_baseline_t067/llm_baseline.csv")
    criterion_reference = read(ROOT / "results/llm_baseline_t067/criterion_assessments.json")
    comparator = "deepseek"
    results = {}
    for role, job in jobs.items():
        path = output_folder / "roles" / f"{role}.json"
        saved_rankings = read(ARCHIVED / role / "ranking.json")["rankings"]
        base_scores = {row["candidate_id"]: row["criterion_score"] for row in saved_rankings}
        candidate_ids = sorted(base_scores)
        rubric = [criterion.model_dump() for criterion in job.evaluation_criteria]
        if path.exists():
            output = read(path)
        else:
            deepseek_answers = {
                candidate_id: criterion_baseline(
                    journal, role, rubric, cv_texts[candidate_id], candidate_id
                )
                for candidate_id in candidate_ids
            }
            listwise_scores = [
                listwise_baseline(
                    journal,
                    role,
                    rubric,
                    {candidate_id: cv_texts[candidate_id] for candidate_id in candidate_ids},
                    job.raw_text,
                    order,
                )
                for order in range(2)
            ]
            output = {
                "criterion_probabilities": deepseek_answers,
                "listwise_orders": listwise_scores,
            }
            write(path, output)
        deepseek_answers, listwise_scores = (
            output["criterion_probabilities"],
            output["listwise_orders"],
        )
        methods = {
            "jev_probability": base_scores,
            f"{comparator}_criterion": {
                candidate_id: sum(
                    label_probabilities["strong"] + 0.5 * label_probabilities["partial"]
                    for label_probabilities in record.values()
                )
                / len(record)
                for candidate_id, record in deepseek_answers.items()
            },
            f"{comparator}_listwise": {
                candidate_id: sum(values[candidate_id] for values in listwise_scores)
                / len(listwise_scores)
                for candidate_id in candidate_ids
            },
            "lexical": {
                candidate_id: sum(
                    mentions(cv_texts[candidate_id], criterion.label)
                    for criterion in job.evaluation_criteria
                )
                for candidate_id in candidate_ids
            },
        }
        scores = {}
        for name, prediction in methods.items():
            scores[name] = {
                metric: (float(metric_value) if math.isfinite(metric_value) else None)
                for metric in ("spearman", "ndcg@5", "p@5")
                for metric_value in [
                    METRICS[metric](
                        [prediction[candidate_id] for candidate_id in candidate_ids],
                        [reference[role][candidate_id] for candidate_id in candidate_ids],
                    )
                ]
            }
        jev_assessments = read(ARCHIVED / role / "assessments.json")
        observations = {"jev": [], comparator: []}
        for candidate_id in candidate_ids:
            targets = {
                evaluation["requirement"]: evaluation["evidence_strength"]
                for evaluation in criterion_reference[role][candidate_id]["evaluations"]
            }
            jev_evaluations = {
                evaluation["requirement"]: evaluation
                for evaluation in jev_assessments[candidate_id]["evaluations"]
            }
            for index, criterion in enumerate(rubric, start=1):
                label = criterion["label"]
                observations["jev"].append(
                    (
                        jev_evaluations[label]["probabilities"],
                        jev_evaluations[label]["evidence_strength"],
                        targets[label],
                    )
                )
                label_probabilities = deepseek_answers[candidate_id][str(index)]
                observations[comparator].append(
                    (
                        label_probabilities,
                        max(LABELS, key=label_probabilities.__getitem__),
                        targets[label],
                    )
                )
        calibration = {}
        for name, entries in observations.items():
            calibration[name] = {
                "decisions": len(entries),
                "agreement": sum(selected == label for _, selected, label in entries)
                / len(entries),
                "brier": sum(
                    sum((label_probabilities[option] - (option == label)) ** 2 for option in LABELS)
                    for label_probabilities, _, label in entries
                )
                / len(entries),
            }
        results[role] = {
            "pool": len(candidate_ids),
            "metrics": scores,
            "criterion_reference": calibration,
            "listwise_changed_top_five": len(
                set(shortlist(listwise_scores[1])) - set(shortlist(listwise_scores[0]))
            ),
        }
        print(f"Comparator pilot completed for {role}.", flush=True)
    return results


def generate_rubric(journal, role, posting, repeat):
    """Ask DeepSeek to pick six skills from the job posting."""
    # Constrain generation to observed posting phrases so unsupported skills cannot enter the rubric.
    from embedding import phrases

    options = sorted(
        {
            phrase
            for phrase in phrases(posting)
            if 2 <= len(phrase) <= 42 and mentions(posting, phrase)
        }
    )
    options_by_id = {str(number): phrase for number, phrase in enumerate(options, start=1)}
    answer_schema = object_schema({"skills": {"type": "array", "items": {"type": "string"}}})

    def validate_indices(data):
        """Accept only six different phrases from the numbered list."""
        selected = data["skills"]
        if not isinstance(selected, list) or len(selected) != 6:
            raise ValueError("Select six phrase IDs.")
        labels = [options_by_id[str(phrase_number)] for phrase_number in selected]
        if len({label.casefold() for label in labels}) != 6:
            raise ValueError("Select six different phrases.")
        return labels

    state = (
        posting + "\nCandidate numbered phrases:\n" + json.dumps(options_by_id, ensure_ascii=False)
    )
    labels = structured(
        journal,
        "Choose IDs of the six most important concrete technical skills or tools. "
        'Use only candidates in the numbered list. Return JSON {"skills":[1,2,3,4,5,6]} '
        "where numbers are the selected IDs, not the skill text.",
        state,
        answer_schema,
        (role, "extract-indexed-rubric", repeat),
        validate_indices,
        temperature=0.4,
    )
    return rubric_from_labels(labels)


def rubric_from_labels(labels):
    """Make a simple rubric from a list of skill names."""
    return [
        EvaluationCriterion(
            label=label,
            instructions=f"Assess CV evidence for practical use of {label}.",
            none=f"No relevant evidence of {label}.",
            partial=f"Mention of {label} or limited practical evidence.",
            strong=f"Concrete work or project evidence of practical use of {label}.",
        )
        for label in labels
    ]


def original_rubric(journal, job, repeat):
    """Ask DeepSeek for a new rubric with the original prompt."""

    def validate(data):
        """Check that the answer is complete and has no repeats."""
        rubric = JobRubric.model_validate(data)
        labels = [criterion.label.strip().casefold() for criterion in rubric.evaluation_criteria]
        if not labels or not all(labels) or len(set(labels)) != len(labels):
            raise ValueError("The regenerated rubric has missing or duplicate skills.")
        return rubric.model_dump()

    answer = journal.chat(
        _JOB_SYSTEM,
        f"Job Posting:\n{job.raw_text}",
        ("original-extraction", job.id, repeat),
        validate,
    )
    return JobRubric.model_validate(answer).evaluation_criteria


def refresh(journal, jobs, cv_texts, output_folder, original=False):
    """Compare runs that keep the rubric with runs that make a new one."""
    fixed = RUNS / "fresh_assessment"
    gate_sweep = read(ROOT / "results/reviewer_protocol/gate_sweep.json")
    results = {}
    for role, job in jobs.items():
        runs_by_kind = {}
        for kind in ("fixed", "refreshed"):
            records = []
            for repeat in range(2):
                path = output_folder / "roles" / role / f"{kind}-{repeat}.json"
                if path.exists():
                    records.append(read(path))
                    continue
                active_job = job
                if kind == "fixed":
                    # Gate is deterministic for the identical archived rubric, encoder, and corpus.
                    candidate_ids = gate_sweep["roles"][role]["thresholds"]["0.67"]["pool"]
                    assessment = read(fixed / "roles" / role / f"{repeat}.json")
                    if set(assessment["score"]) != set(candidate_ids):
                        raise ValueError("The fixed condition does not cover the reproduced pool.")
                    base_scores = assessment["score"]
                else:
                    rubric = (
                        original_rubric(journal, job, repeat)
                        if original
                        else generate_rubric(journal, role, job.raw_text, repeat)
                    )
                    active_job = job.model_copy(update={"evaluation_criteria": rubric})
                    candidate_ids = pools_at_thresholds(gate_scores(active_job, cv_texts), [0.67])[
                        "0.67"
                    ]
                    questions = make_questions(active_job)
                    base_scores = aggregate_scores(
                        {
                            candidate_id: journal.jev(
                                cv_texts[candidate_id],
                                questions,
                                ("refresh", role, repeat, candidate_id),
                            )
                            for candidate_id in candidate_ids
                        }
                    )
                adjusted = tournament(
                    journal,
                    active_job,
                    cv_texts,
                    base_scores,
                    ("local-pilot", kind, role, repeat),
                    repeat,
                )
                record = {
                    "pool": candidate_ids,
                    "criterion_rank": shortlist(base_scores),
                    "final": shortlist(adjusted),
                    "rubric": [
                        criterion.model_dump() for criterion in active_job.evaluation_criteria
                    ],
                }
                write(path, record)
                records.append(record)
                print(
                    f"{kind.capitalize()} workflow completed for {role}, run {repeat + 1} ({len(candidate_ids)} CVs).",
                    flush=True,
                )
            runs_by_kind[kind] = records
        results[role] = {
            kind: {
                "pool_sizes": [len(run["pool"]) for run in repeat_records],
                "shortlist_sizes": [len(run["final"]) for run in repeat_records],
                "pool_overlap": len(
                    set(repeat_records[0]["pool"]) & set(repeat_records[1]["pool"])
                ),
                "shortlist_overlap": len(
                    set(repeat_records[0]["final"]) & set(repeat_records[1]["final"])
                ),
                "rubric_labels": [
                    [criterion["label"] for criterion in run["rubric"]] for run in repeat_records
                ],
            }
            for kind, repeat_records in runs_by_kind.items()
        }
        results[role]["fixed_vs_refreshed_top_five_overlap"] = [
            len(set(fixed_run["final"]) & set(refreshed_run["final"]))
            for fixed_run, refreshed_run in zip(runs_by_kind["fixed"], runs_by_kind["refreshed"])
        ]
    return results


def trigrams(text):
    """Split text into groups of three words."""
    words = re.findall(r"[\w+#]+", text.casefold())
    return set(zip(words, words[1:], words[2:]))


def posting_overlap(first, second):
    """Measure how much of the shorter text also appears in the other one."""
    overlap = min(len(first), len(second))
    return len(first & second) / overlap if overlap else 0.0


def technical_posting(posting):
    """Keep requirement text and exclude employment-policy boilerplate from the held-out prompts."""
    heading = re.compile(
        r"(?im)^\s*[*# ]*(?:requirements|qualifications|a mix of skills you have)"
        r"[*# :]*\s*$"
    )
    closing_section = re.compile(
        r"(?im)^\s*(?:Our compensation|The pay range|We offer comprehensive benefits|"
        r".{0,80}provides comprehensive benefits|Inclusion is|Equal Opportunity|"
        r"By clicking).*$"
    )
    match = heading.search(posting)
    text = posting[match.end() :] if match else posting
    text = closing_section.split(text, maxsplit=1)[0]
    return "\n".join(
        line
        for line in text.splitlines()
        if not re.search(
            r"(?i)\b(disability status|medical insurance|401\s*\(k\)|"
            r"equal opportunity|mental health support|protected veteran)\b",
            line,
        )
    ).strip()


def heldout(journal, jobs, cv_texts, output_folder):
    """Try the workflow on job postings and CVs that were not used before."""
    existing = [trigrams(job.raw_text) for job in jobs.values()]
    admitted = {
        row["candidate_id"]
        for path in ARCHIVED.glob("*/ranking.json")
        for row in read(path)["rankings"]
    }
    unseen = {
        candidate_id: cv_text
        for candidate_id, cv_text in cv_texts.items()
        if candidate_id not in admitted
    }
    with (ROOT / "job-profile/clean_jobs.csv").open(encoding="utf-8-sig", newline="") as handle:
        postings = sorted(csv.DictReader(handle), key=lambda item: int(item["id"]))
    eligible = []
    for family in ("network engineer", "analytics engineer"):
        for row in postings:
            if family not in row["title"].casefold() or len(row["description"]) < 1000:
                continue
            shingles = trigrams(row["description"])
            overlap = max(posting_overlap(shingles, known_posting) for known_posting in existing)
            if overlap < 0.8:
                eligible.append((row, overlap))
                break
    results = {}
    for row, overlap in eligible:
        role = f"heldout-{row['id']}"
        path = output_folder / "roles" / f"{role}.json"
        if path.exists():
            data = read(path)
        else:
            posting = technical_posting(row["description"])
            rubric = generate_rubric(journal, role, posting, 0)
            job = JobProfile(id=role, raw_text=posting, evaluation_criteria=rubric)
            gates = pools_at_thresholds(gate_scores(job, unseen), [0.64, 0.67, 0.70])
            candidates = sorted(set().union(*map(set, gates.values())))
            questions = make_questions(job)
            scores = aggregate_scores(
                {
                    candidate_id: journal.jev(
                        unseen[candidate_id], questions, (role, "unseen", candidate_id)
                    )
                    for candidate_id in candidates
                }
            )
            data = {
                "pool": gates,
                "scored": len(scores),
                "labels": [criterion.label for criterion in rubric],
            }
            write(path, data)
        results[row["id"]] = {
            "title": row["title"],
            "evaluated_cvs": len(unseen),
            "rubric_labels": data["labels"],
            "max_archived_posting_overlap": overlap,
            "admitted": {
                threshold: len(candidate_ids) for threshold, candidate_ids in data["pool"].items()
            },
            "scored": data["scored"],
        }
        print(f"Held-out posting {row['id']} completed.", flush=True)
    if not results:
        raise ValueError("No held-out postings met the selection rule.")
    return results


def listwise_permutation(journal, jobs, cv_texts, output_folder):
    """Ask DeepSeek to rank all candidates, in two different starting orders."""
    reference = read_scores_csv(ROOT / "results/llm_baseline_t067/llm_baseline.csv")
    results = {}
    for role, job in jobs.items():
        candidate_ids = sorted(reference[role])
        rankings = []
        for order, presented_ids in enumerate((candidate_ids, candidate_ids[::-1])):
            aliases = {
                chr(ord("A") + position): candidate_id
                for position, candidate_id in enumerate(presented_ids)
            }
            schema = object_schema(
                {
                    "ranking": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(aliases)},
                        "minItems": len(aliases),
                        "maxItems": len(aliases),
                    }
                }
            )
            state = json.dumps(
                {
                    "rubric": [criterion.model_dump() for criterion in job.evaluation_criteria],
                    "cvs": {name: cv_texts[candidate_id] for name, candidate_id in aliases.items()},
                },
                ensure_ascii=False,
            )

            def validate(response):
                """Check that the answer is complete and has no repeats."""
                sequence = response["ranking"]
                if len(sequence) != len(aliases) or set(sequence) != set(aliases):
                    raise ValueError("The ranking must include each applicant once.")
                return [aliases[name] for name in sequence]

            ranked = structured(
                journal,
                "Read all CVs and rank the applicants jointly by evidence for the rubric. "
                "Return a JSON array of all identifiers, each exactly once, best match first. "
                "The input order is arbitrary and carries no information.",
                state,
                schema,
                (role, "listwise-permutation", order),
                validate,
                temperature=0.25,
            )
            rankings.append(ranked)
        write(output_folder / "roles" / f"{role}.json", {"rankings": rankings})
        values = {
            candidate_id: -sum(ranking.index(candidate_id) for ranking in rankings)
            for candidate_id in candidate_ids
        }
        metrics = {}
        for metric in ("spearman", "ndcg@5", "p@5"):
            value = METRICS[metric](
                [values[candidate_id] for candidate_id in candidate_ids],
                [reference[role][candidate_id] for candidate_id in candidate_ids],
            )
            metrics[metric] = value if math.isfinite(value) else None
        results[role] = {
            "pool": len(candidate_ids),
            "metrics": metrics,
            "top_five_overlap": len(set(rankings[0][:5]) & set(rankings[1][:5])),
        }
        print(f"Direct listwise ranking finished for {role}.", flush=True)
    return results


def heldout_probe(journal, jobs, cv_texts, output_folder, gate_run):
    """Score withheld CVs regardless of the gate as a model-only diagnostic."""
    source = read(gate_run / "summary.json")
    previous = {
        row["candidate_id"]
        for path in ARCHIVED.glob("*/ranking.json")
        for row in read(path)["rankings"]
    }
    candidate_ids = sorted(set(cv_texts) - previous)
    results = {}
    for posting_id, role in source["output"].items():
        if len(candidate_ids) != role["evaluated_cvs"]:
            raise ValueError("Withheld CV set changed after the gate run.")
        job = JobProfile(
            id=f"probe-{posting_id}",
            raw_text="",
            evaluation_criteria=rubric_from_labels(role["rubric_labels"]),
        )
        questions = make_questions(job)
        answers = {
            candidate_id: journal.jev(
                cv_texts[candidate_id], questions, ("ungated-probe", posting_id, candidate_id)
            )
            for candidate_id in candidate_ids
        }
        scores = aggregate_scores(answers)
        write(output_folder / "roles" / f"{posting_id}.json", {"scores": scores})
        results[posting_id] = {
            "scored_without_gate": len(scores),
            "minimum": min(scores.values()),
            "maximum": max(scores.values()),
            "mean": sum(scores.values()) / len(scores),
            "at_least_half": sum(value >= 0.5 for value in scores.values()),
        }
        print(f"Ungated model assessment finished for held-out posting {posting_id}.", flush=True)
    return results


def main():
    """Read the options, run the chosen experiment, and save its summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("compare", "refresh", "refresh-original", "heldout", "listwise", "heldout-probe"),
    )
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--gate-run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--request-budget", type=int, default=500)
    args = parser.parse_args()
    if args.request_budget < 1:
        parser.error("Request budget must be positive.")
    if args.gate_run is None:
        args.gate_run = RUNS / "deepseek_heldout"
    cv_texts = {candidate.id: candidate.raw_text for candidate in load_candidates(ROOT / "cv")}
    jobs = {role: load_cached_rubric(role) for role in ROLES}
    if args.mode in ("heldout", "heldout-probe"):
        from pipeline import load_job_profiles

        jobs = {job.id: job for job in load_job_profiles(ROOT / "job-profile")}
    plan = {
        "mode": args.mode,
        "roles": list(jobs),
        "model": args.model,
        "provider": "deepseek",
        "dataset_digest": identifier(
            cv_texts, {role: job.model_dump() for role, job in jobs.items()}
        ),
    }
    if args.mode == "heldout-probe":
        plan["gate_run_digest"] = identifier(read(args.gate_run / "summary.json")["output"])
    path = args.out / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Pilot design changed. Use a new output directory.")
    write(path, plan)
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    keys = {
        name: config.get(f"CANDIDATE_RANKING_{name.upper()}_API_KEY")
        for name in ("jev", "deepseek")
    }
    if args.mode in ("refresh", "refresh-original", "heldout", "heldout-probe") and not keys["jev"]:
        raise ValueError("Jev credentials are required for this pilot.")
    if args.mode != "heldout-probe" and not keys["deepseek"]:
        raise ValueError("DeepSeek credentials are required.")
    journal = RequestJournal(args.out, args.model, args.request_budget, keys)
    try:
        modes = {
            "compare": compare,
            "refresh": refresh,
            "heldout": heldout,
            "listwise": listwise_permutation,
        }
        if args.mode == "heldout-probe":
            output = heldout_probe(journal, jobs, cv_texts, args.out, args.gate_run)
        elif args.mode == "refresh-original":
            output = refresh(journal, jobs, cv_texts, args.out, original=True)
        else:
            output = modes[args.mode](journal, jobs, cv_texts, args.out)
    finally:
        journal.close()
    from compare_controlled_pairs import journal_summary

    write(
        args.out / "summary.json",
        {"plan": plan, "output": output, "journal": journal_summary(args.out)},
    )


if __name__ == "__main__":
    main()
