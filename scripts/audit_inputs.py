"""Check that the saved Jev answers belong to the current CVs and rubrics."""

import argparse
import hashlib
import json
from pathlib import Path

from common import ROOT
from dotenv import load_dotenv

import api_cache
from assessment import make_questions
from jev_client import JEV_MODEL_ID, build_request
from llm_baseline import _SYSTEM, load_cached_rubric
from pipeline import load_candidates


def audit_role(job_dir, candidates):
    """Compare the saved answers of one role with the cached requests."""
    rubric = load_cached_rubric(job_dir.name)
    questions = make_questions(rubric)
    saved = json.loads((job_dir / "assessments.json").read_text(encoding="utf-8"))
    ranking = json.loads((job_dir / "ranking.json").read_text(encoding="utf-8"))
    candidate_ids = [row["candidate_id"] for row in ranking["rankings"]]
    if len(candidate_ids) != len(set(candidate_ids)) or set(candidate_ids) != set(saved):
        raise ValueError(f"Candidate coverage differs: {job_dir.name}")

    matched = 0
    missing = []
    changed = []
    request_keys = []
    expected_criteria = [criterion.label for criterion in rubric.evaluation_criteria]
    for candidate_id in candidate_ids:
        request = build_request(candidates[candidate_id].raw_text, questions)
        key = api_cache.make_key("jev", request)
        request_keys.append(key)
        cached = api_cache.get("jev", key)
        if cached is None:
            missing.append(candidate_id)
            continue
        answers = {answer["key"]: answer for answer in cached["answers"]}
        evaluations = saved[candidate_id]["evaluations"]
        if [evaluation["requirement"] for evaluation in evaluations] != expected_criteria:
            raise ValueError(f"Criteria differ: {job_dir.name}/{candidate_id}")
        answers_match = True
        for question, evaluation in zip(questions, evaluations):
            answer = answers.get(question.key)
            if answer is None:
                answers_match = False
                break
            if answer["value"] != evaluation["evidence_strength"]:
                answers_match = False
            if answer.get("probabilities") != evaluation.get("probabilities"):
                answers_match = False
        if answers_match:
            matched += 1
        else:
            changed.append(candidate_id)

    return {
        "n_pool": len(candidate_ids),
        "n_matched": matched,
        "missing_current_request": missing,
        "mismatched_saved_answers": changed,
        "rubric_sha256": hashlib.sha256(rubric.model_dump_json().encode("utf-8")).hexdigest(),
        "jev_request_keys_sha256": hashlib.sha256(
            "\n".join(sorted(request_keys)).encode()
        ).hexdigest(),
    }


def main():
    """Check every role and save the report."""
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "run-t067-r3")
    parser.add_argument("--cv-dir", type=Path, default=ROOT / "cv")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results" / "llm_comparison_t067" / "input_audit.json"
    )
    args = parser.parse_args()
    candidates = {candidate.id: candidate for candidate in load_candidates(args.cv_dir)}
    roles = {}
    for job_dir in sorted(args.run.iterdir()):
        if not (job_dir / "ranking.json").exists():
            continue
        result = audit_role(job_dir, candidates)
        roles[job_dir.name] = result
        print(f"{job_dir.name}: {result['n_matched']}/{result['n_pool']} matched", flush=True)
    source_run = args.run.resolve()
    if source_run.is_relative_to(ROOT):
        source_run = source_run.relative_to(ROOT)
    report = {
        "source_run": source_run.as_posix(),
        "jev_model": JEV_MODEL_ID,
        "llm_system_prompt_sha256": hashlib.sha256(_SYSTEM.encode()).hexdigest(),
        "n_roles": len(roles),
        "n_role_candidate_pairs": sum(role["n_pool"] for role in roles.values()),
        "n_matched": sum(role["n_matched"] for role in roles.values()),
        "roles": roles,
        "scope": "Current rubric instructions, label definitions and CV text reproduce the cached Jev request and saved answers. LLM uses these rubric fields and CV text with its text/JSON wrapper.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not roles or report["n_matched"] != report["n_role_candidate_pairs"]:
        raise SystemExit("Input audit is incomplete")
    print(f"Audit saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
