import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

from dotenv import load_dotenv
import api_cache

load_dotenv()
api_cache.turn_off_tracing_when_offline()

from langfuse.openai import OpenAI
from assessment import WEIGHTS
from parallel import pmap
from pipeline import load_candidates, load_job_profiles

ROOT = Path(__file__).resolve().parent.parent
cached_chat = api_cache.cached_chat

_SYSTEM = """\
You evaluate a candidate CV against a list of job criteria.
For EACH criterion, choose one label using that criterion's definitions: "strong", "partial", or "none".
Judge only on evidence in the CV. Ignore the candidate's name and CV formatting.
Return JSON only: {"answers": [{"criterion": "<label>", "strength": "strong|partial|none"}]} with one entry per criterion, in order."""


# Load the saved rubric of one job.
def load_cached_rubric(job_id, rubrics_dir=None):
    from models import JobProfile

    path = (rubrics_dir or ROOT / "rubrics") / f"{job_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no saved rubric for {job_id} in {path.parent}")
    return JobProfile.model_validate(json.loads(path.read_text(encoding="utf-8"))["value"])


# Read the old results of jobs that are not scored again.
def read_other_jobs(path, replaced_jobs):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["job"] not in replaced_jobs]


# Take exactly the same candidates as the Jev run.
def pools_from_run(run_dir, jobs, candidates):
    candidates_by_id = {candidate.id: candidate for candidate in candidates}
    pools = {}
    for job in jobs:
        path = Path(run_dir) / job.id / "ranking.json"
        ranking = json.loads(path.read_text(encoding="utf-8"))
        if ranking.get("job_profile_id") != job.id:
            raise ValueError(f"job_profile_id does not match in {path}")
        candidate_ids = [row["candidate_id"] for row in ranking["rankings"]]
        if not candidate_ids or len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"empty pool or duplicate candidates in {path}")
        missing = set(candidate_ids) - set(candidates_by_id)
        if missing:
            raise ValueError(f"CVs from the run not found for {job.id}: {sorted(missing)}")
        pools[job.id] = [candidates_by_id[candidate_id] for candidate_id in candidate_ids]
    return pools


# Write the question for DeepSeek: the list of criteria, then the CV text.
def build_prompt(rubric, cv_text):
    lines = []
    for number, criterion in enumerate(rubric.evaluation_criteria, 1):
        lines.append(
            f"{number}. {criterion.label}\n   guidance: {criterion.instructions}\n"
            f"   strong: {criterion.strong}\n   partial: {criterion.partial}\n   none: {criterion.none}"
        )
    return "CRITERIA:\n" + "\n".join(lines) + f"\n\nCANDIDATE CV:\n{cv_text}"


# Read DeepSeek's answer and check that every criterion is answered exactly once.
def parse_answers(content, rubric):
    answers = json.loads(content)["answers"]
    criteria = rubric.evaluation_criteria
    if not criteria or len(answers) != len(criteria):
        raise ValueError("the number of answers differs from the number of criteria")
    expected = {criterion.label.strip().casefold(): criterion.label for criterion in criteria}
    if len(expected) != len(criteria):
        raise ValueError("duplicate criterion names in the rubric")
    labels = {}
    for answer in answers:
        name = str(answer["criterion"]).strip().casefold()
        if name not in expected:
            name = re.sub(r"^\d+[.)]\s*", "", name, count=1)
        strength = str(answer["strength"]).strip().lower()
        if name not in expected or name in labels or strength not in WEIGHTS:
            raise ValueError(f"invalid criterion or label in the answer: {name!r}, {strength!r}")
        labels[name] = strength
    return [
        {
            "requirement": criterion.label,
            "evidence_strength": labels[criterion.label.strip().casefold()],
        }
        for criterion in criteria
    ]


# Ask DeepSeek to judge one CV. Try again when the answer has the wrong format.
def evaluate_candidate(client, model, rubric, cv_text, max_attempts=3):
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": build_prompt(rubric, cv_text)},
    ]
    for attempt in range(max_attempts):
        completion = cached_chat(
            client,
            "llm_baseline",
            model=model,
            temperature=0,
            messages=messages,
            response_format={"type": "json_object"},
            salt="" if attempt == 0 else f"llm-baseline-format-retry-{attempt}",
        )
        try:
            evaluations = parse_answers(completion.choices[0].message.content, rubric)
            score = sum(
                WEIGHTS[evaluation["evidence_strength"]] for evaluation in evaluations
            ) / len(evaluations)
            return score, evaluations
        except (ValueError, KeyError, TypeError) as error:
            if attempt == max_attempts - 1:
                raise ValueError(
                    f"invalid baseline output after {max_attempts} attempts: {error}"
                ) from error
    raise ValueError("max_attempts must be positive")


# Replace the old file with the new one. Try again when the file is locked.
def replace_checkpoint(temp_path, path):
    # A Windows file sync client can briefly lock a previous checkpoint.
    for delay in (0.1, 0.25, 0.5, 1.0):
        try:
            os.replace(temp_path, path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
    os.replace(temp_path, path)


# Save the scores, the labels, and the notes about the run.
def save_outputs(out_dir, rows, assessments, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "llm_baseline.csv"
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["job", "rank", "candidate", "score"])
        writer.writeheader()
        writer.writerows(rows)
    replace_checkpoint(temporary_path, path)
    for name, data in (
        ("criterion_assessments.json", assessments),
        ("run_metadata.json", metadata),
    ):
        path = out_dir / name
        temporary_path = path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        replace_checkpoint(temporary_path, path)


# Read the options, judge every candidate with DeepSeek, and save the results.
def main():
    load_dotenv()
    api_cache.turn_off_tracing_when_offline()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "llm_baseline_t067")
    parser.add_argument("--cv-dir", type=Path, default=ROOT / "cv")
    parser.add_argument("--job-dir", type=Path, default=ROOT / "job-profile")
    parser.add_argument("--rubrics-dir", type=Path, default=ROOT / "rubrics")
    parser.add_argument(
        "--pool-run",
        type=Path,
        required=True,
        help="use exactly the candidates of this Jev run",
    )
    parser.add_argument(
        "--jobs",
        default=None,
        help="job ids separated by commas (default: all in job-dir), such as data-engineer",
    )
    parser.add_argument(
        "--model", default=os.getenv("CANDIDATE_RANKING_DEEPSEEK_MODEL", "deepseek-flash")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    key = os.getenv("CANDIDATE_RANKING_DEEPSEEK_API_KEY")
    if not key and not api_cache.offline():
        raise SystemExit("CANDIDATE_RANKING_DEEPSEEK_API_KEY is not set in .env")

    jobs = load_job_profiles(args.job_dir)
    if args.jobs:
        wanted = {job_id.strip() for job_id in args.jobs.split(",")}
        jobs = [job for job in jobs if job.id in wanted]
        if not jobs:
            raise SystemExit(f"no job matches --jobs {args.jobs}")
    candidates = load_candidates(args.cv_dir)
    client = OpenAI(base_url="https://api.deepseek.com", api_key=key or "cache-only")
    rubrics = {job.id: load_cached_rubric(job.id, args.rubrics_dir) for job in jobs}
    pools = pools_from_run(args.pool_run, jobs, candidates)
    for job in jobs:
        saved = json.loads(
            (args.pool_run / job.id / "assessments.json").read_text(encoding="utf-8")
        )
        expected = [criterion.label for criterion in rubrics[job.id].evaluation_criteria]
        for candidate in pools[job.id]:
            actual = [item["requirement"] for item in saved[candidate.id]["evaluations"]]
            if actual != expected:
                raise SystemExit(
                    f"the rubric differs from the Jev assessment: {job.id}/{candidate.id}"
                )
    print(
        "baseline per criterion | pool: "
        + ", ".join(f"{job}={len(pool)}" for job, pool in pools.items()),
        flush=True,
    )
    out_path = args.out / "llm_baseline.csv"
    rows = read_other_jobs(out_path, {job.id for job in jobs})
    assessments_path = args.out / "criterion_assessments.json"
    assessments = (
        json.loads(assessments_path.read_text(encoding="utf-8"))
        if assessments_path.exists()
        else {}
    )
    metadata_path = args.out / "run_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    metadata.update(
        {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "temperature": 0,
            "pool_run": args.pool_run.as_posix(),
            "system_prompt_sha256": hashlib.sha256(_SYSTEM.encode("utf-8")).hexdigest(),
            "scoring": {"strong": 1, "partial": 0.5, "none": 0},
        }
    )
    metadata.setdefault("roles", {})
    failures = []
    for job in jobs:
        rubric = rubrics[job.id]
        pool = pools[job.id]

        # Judge one candidate. When it fails, show the error and go on.
        def evaluate_one(candidate, rubric=rubric):
            try:
                score, evaluations = evaluate_candidate(
                    client, args.model, rubric, candidate.raw_text
                )
                return candidate.id, score, evaluations
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                print(f"  [{job.id}/{candidate.id}] failed: {error}", flush=True)
                return candidate.id, None, None

        scored = [
            result for result in pmap(evaluate_one, pool, args.workers) if result[1] is not None
        ]
        scored.sort(key=lambda result: (-result[1], result[0]))
        assessments[job.id] = {
            candidate_id: {"evaluations": evaluations} for candidate_id, _, evaluations in scored
        }
        for rank, (candidate_id, score, _) in enumerate(scored, 1):
            rows.append(
                {"job": job.id, "rank": rank, "candidate": candidate_id, "score": f"{score:.6f}"}
            )
        metadata["roles"][job.id] = {
            "n_expected": len(pool),
            "n_scored": len(scored),
            "n_criteria": len(rubric.evaluation_criteria),
            "rubric_sha256": hashlib.sha256(rubric.model_dump_json().encode("utf-8")).hexdigest(),
        }
        save_outputs(args.out, rows, assessments, metadata)
        print(f"  [{job.id}] {len(scored)}/{len(pool)} scored; checkpoint saved", flush=True)
        if len(scored) != len(pool):
            failures.append(job.id)
    print(f"done -> {out_path}")
    if failures:
        raise SystemExit(f"the baseline is incomplete: {', '.join(failures)}")


if __name__ == "__main__":
    main()
