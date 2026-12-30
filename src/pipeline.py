import argparse
import json
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import api_cache

api_cache.turn_off_tracing_when_offline()

from langfuse.decorators import langfuse_context, observe
from langfuse.openai import OpenAI
from pypdf import PdfReader

import cache
from parallel import pmap
from pool import select_pool
from models import Candidate, JobProfile, RunConfig, slugify
from assessment import assess
from extraction import extract_criteria, _JOB_SYSTEM
from jev_client import JevClient
from ranking import rank_candidates
from output import write_run_output, write_job_ranking, write_shortlist

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Read the settings from .env and apply them to RunConfig.
def load_env(config):
    env_map = {
        "CANDIDATE_RANKING_JP_DIR": ("jp_dir", Path),
        "CANDIDATE_RANKING_CV_DIR": ("cv_dir", Path),
        "CANDIDATE_RANKING_RUNS_DIR": ("runs_dir", Path),
        "CANDIDATE_RANKING_RUBRICS_DIR": ("rubrics_dir", Path),
        "CANDIDATE_RANKING_MAX_JPS": ("max_jps", int),
        "CANDIDATE_RANKING_MAX_CANDIDATES": ("max_candidates", int),
        "CANDIDATE_RANKING_MIN_SKILL_MATCHES": ("min_skill_matches", int),
        "CANDIDATE_RANKING_DEEPSEEK_API_KEY": ("deepseek_api_key", str),
        "CANDIDATE_RANKING_DEEPSEEK_MODEL": ("deepseek_model", str),
        "CANDIDATE_RANKING_NUM_PARALLEL": ("num_parallel", int),
        "CANDIDATE_RANKING_JEV_API_KEY": ("jev_api_key", str),
        "CANDIDATE_RANKING_ENSEMBLE_REPEATS": ("ranking_ensemble_repeats", int),
        "CANDIDATE_RANKING_JOB_FILTER": (
            "job_filter",
            lambda job_names: [job_name.strip() for job_name in job_names.split(",")],
        ),
    }
    overrides = {}
    for env_var, (field_name, convert) in env_map.items():
        value = os.environ.get(env_var)
        if not value:
            continue
        overrides[field_name] = convert(value)
    return replace(config, **overrides)


# Load every job posting (.txt) in the folder as a JobProfile.
def load_job_profiles(jp_dir):
    job_profiles = []
    for path in sorted(jp_dir.glob("*.txt")):
        raw_text = path.read_text(encoding="utf-8").strip()
        job_profiles.append(JobProfile(id=slugify(path.stem), raw_text=raw_text))
    return job_profiles


# Read the text of a candidate's PDF file and remove extra spaces.
def parse_pdf(path):
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text(extraction_mode="layout") or "")
    raw_text = re.sub(r"[ \t]{2,}", " ", "\n".join(pages)).strip()
    return raw_text


# Load every CV in the folder.
def load_candidates(cv_dir):
    candidates = []
    for path in sorted(cv_dir.glob("*.pdf"), key=lambda pdf_path: pdf_path.name.lower()):
        raw_text = parse_pdf(path)
        candidates.append(Candidate(id=slugify(path.stem), raw_text=raw_text))
    return candidates


# Step 1: load all job postings and CVs.
def load_inputs(config):
    jobs = load_job_profiles(config.jp_dir)
    candidates = load_candidates(config.cv_dir)
    if config.max_jps is not None:
        jobs = jobs[: config.max_jps]
    if config.job_filter is not None:
        jobs = [job for job in jobs if job.id in config.job_filter]
    return jobs, candidates


# Step 2: load the rubric of each job. When there is none, ask DeepSeek to make one and save it.
def load_rubrics(config, jobs, client):
    rubrics = {}
    for job in jobs:
        rubric = cache.load_or_compute(
            config.rubrics_dir,
            job.id,
            JobProfile,
            _JOB_SYSTEM + job.raw_text,
            lambda job=job: extract_criteria(job, client, config.deepseek_model),
        )
        rubrics[job.id] = rubric.model_copy(update={"id": job.id})
    return rubrics


# Run the whole pipeline: load the data and rubrics, judge the CVs, and rank the candidates.
@observe(name="jev-deepseek-applicant-ranking-run")
def run(run_id=None, *, replay_pool=None):
    config = RunConfig.full(PROJECT_ROOT)
    config = load_env(config)

    if replay_pool is not None and not api_cache.offline():
        raise ValueError("--replay-pool requires offline mode")

    run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    print(f"Run ID: {run_id}")

    if not config.deepseek_api_key and not api_cache.offline():
        raise RuntimeError("CANDIDATE_RANKING_DEEPSEEK_API_KEY not set — add it to .env")
    if not config.jev_api_key and not api_cache.offline():
        raise RuntimeError("CANDIDATE_RANKING_JEV_API_KEY not set — add it to .env")

    deepseek = OpenAI(
        base_url="https://api.deepseek.com", api_key=config.deepseek_api_key or "cache-only"
    )
    jev = JevClient(api_token=config.jev_api_key or "cache-only")

    jobs, candidates = load_inputs(config)
    job_rubrics = load_rubrics(config, jobs, deepseek)

    # Step 3: select the candidates of each job, then ask Jev to judge their CVs.
    assessment_pairs = []
    for job in jobs:
        rubric = job_rubrics[job.id]
        if replay_pool is None:
            pool = select_pool(rubric, candidates, config.min_skill_matches, config.max_candidates)
            print(
                f"  [{job.id}] pool {len(pool)} of {len(candidates)} (min {config.min_skill_matches} matching skills)"
            )
            if config.max_candidates is not None and len(pool) < config.max_candidates:
                print(
                    f"    WARNING: asked for {config.max_candidates} CVs, but only {len(pool)} qualify"
                )
        else:
            path = replay_pool / job.id / "assessments.json"
            # Keep the original CV input order for ties and pairwise requests.
            saved_ids = set(json.loads(path.read_text(encoding="utf-8")))
            pool = [candidate for candidate in candidates if candidate.id in saved_ids]
            if {candidate.id for candidate in pool} != saved_ids:
                raise ValueError(
                    f"Saved pool for {job.id} contains CVs missing from the input folder"
                )
            print(f"  [{job.id}] replaying {len(pool)} screened CVs from {len(candidates)} inputs")
        assessment_pairs.extend((rubric, candidate) for candidate in pool)
    if not assessment_pairs:
        raise RuntimeError(
            f"No job-candidate pairs to assess ({len(jobs)} jobs, {len(candidates)} candidates)."
        )
    print(f"  assessing {len(assessment_pairs)} pairs")

    # Judge one CV for one job.
    def assess_one_pair(pair):
        job, candidate = pair
        assessment = assess(job, candidate, jev, include_evidence=replay_pool is None)
        return {"job_id": job.id, "candidate_id": candidate.id, "assessment": assessment}

    all_results = pmap(assess_one_pair, assessment_pairs, config.num_parallel)

    write_run_output(config.runs_dir, run_id, all_results)

    # Step 4: collect the judgments per job and rank the candidates.
    job_assessments = {}
    for result in all_results:
        job_id = result["job_id"]
        if job_id not in job_assessments:
            job_assessments[job_id] = {}
        job_assessments[job_id][result["candidate_id"]] = result["assessment"]

    cv_texts = {}
    for candidate in candidates:
        cv_texts[candidate.id] = candidate.raw_text

    for job in jobs:
        job_with_rubric = job_rubrics[job.id]
        assessments = job_assessments.get(job.id, {})
        if not assessments:
            write_job_ranking(config.runs_dir / run_id, job_with_rubric, {}, {})
            continue

        scores, metrics = rank_candidates(
            job_with_rubric,
            assessments,
            jev,
            ensemble_repeats=config.ranking_ensemble_repeats,
            candidate_texts=cv_texts,
            workers=config.num_parallel,
        )
        write_job_ranking(
            config.runs_dir / run_id, job_with_rubric, assessments, scores, metrics=metrics
        )
        print(f"  [{job.id}] {len(assessments)} candidates ranked")

    return config.runs_dir / run_id


# Only select the candidates that match enough skills, without judging their CVs.
@observe(name="jev-deepseek-applicant-ranking-shortlist")
def shortlist(run_id=None):
    config = RunConfig.full(PROJECT_ROOT)
    config = load_env(config)

    run_id = run_id or f"shortlist-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    print(f"Run ID: {run_id}")

    if not config.deepseek_api_key:
        raise RuntimeError("CANDIDATE_RANKING_DEEPSEEK_API_KEY not set — add it to .env")

    deepseek = OpenAI(base_url="https://api.deepseek.com", api_key=config.deepseek_api_key)

    jobs, candidates = load_inputs(config)
    job_rubrics = load_rubrics(config, jobs, deepseek)

    shortlists = {}
    for job in jobs:
        rubric = job_rubrics[job.id]
        pool = select_pool(rubric, candidates, config.min_skill_matches, config.max_candidates)
        shortlists[job.id] = [candidate.id for candidate in pool]
        print(
            f"  [{job.id}] {len(pool)} of {len(candidates)} (min {config.min_skill_matches} matching skills)"
        )

    write_shortlist(config.runs_dir, run_id, shortlists)
    return config.runs_dir / run_id


# Read the command from the terminal: "run" or "shortlist".
def main():
    load_dotenv()
    api_cache.turn_off_tracing_when_offline()
    parser = argparse.ArgumentParser(prog="pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--run-id", default=None)
    run_parser.add_argument(
        "--replay-pool",
        type=Path,
        help="Offline only: reuse a saved run's candidate IDs and skip embedding-based excerpt extraction.",
    )
    shortlist_parser = subparsers.add_parser("shortlist")
    shortlist_parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if args.command == "run":
        run_dir = run(run_id=args.run_id, replay_pool=args.replay_pool)
        print(f"Run complete: {run_dir}")
        if not api_cache.offline():
            langfuse_context.flush()
    elif args.command == "shortlist":
        shortlist_dir = shortlist(run_id=args.run_id)
        print(f"Shortlist complete: {shortlist_dir}")
        if not api_cache.offline():
            langfuse_context.flush()


if __name__ == "__main__":
    main()
