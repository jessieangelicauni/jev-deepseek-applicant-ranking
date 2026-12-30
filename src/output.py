import json

from assessment import score, score_breakdown, score_profile


# Save the assessments of each job in its own folder, as assessments.json.
def write_run_output(runs_dir, run_id, assessment_results):
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    assessments_per_job = {}
    for result in assessment_results:
        job_id = result["job_id"]
        candidate_id = result["candidate_id"]
        if job_id not in assessments_per_job:
            assessments_per_job[job_id] = {}
        assessments_per_job[job_id][candidate_id] = result["assessment"].model_dump()

    for job_id, candidate_assessments in assessments_per_job.items():
        job_dir = run_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "assessments.json").write_text(
            json.dumps(candidate_assessments, indent=2), encoding="utf-8"
        )

    return run_dir


# Save the list of selected candidates of each job.
def write_shortlist(runs_dir, run_id, shortlists):
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "shortlist.json").write_text(json.dumps(shortlists, indent=2), encoding="utf-8")

    lines = ["# Shortlist", ""]
    total = 0
    for job_id, candidate_ids in shortlists.items():
        total += len(candidate_ids)
        lines.append(f"- **{job_id}**: {len(candidate_ids)} candidates")
    lines.append("")
    lines.append(f"Total: {total} job-candidate pairs")
    (run_dir / "shortlist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Build the final ranking from the scores and write ranking.md and ranking.json.
def write_job_ranking(run_dir, job, assessments, scores, metrics=None):
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)

    lines = [
        f"# Ranking: {job.id}",
        "",
        "> Ranked primarily by a transparent, per-criterion evidence score; "
        "Jev's pairwise judgment only breaks ties among candidates the "
        "transparent score alone can't separate.",
        "",
    ]
    rows = []
    for rank, candidate_id in enumerate(ranked, start=1):
        final_score = scores[candidate_id]
        assessment = assessments.get(candidate_id)

        if assessment is not None:
            fit_score = score(assessment)
            breakdown = score_breakdown(assessment)
            profile = score_profile(assessment)
        else:
            fit_score = None
            breakdown = []
            profile = None

        if fit_score is not None:
            score_display = (
                f"score={fit_score:.3f} "
                f"[strong={profile['strong']:.2f} partial={profile['partial']:.2f} none={profile['none']:.2f}], "
            )
        else:
            score_display = ""

        lines.append(f"{rank}. **{candidate_id}** ({score_display}final_score={final_score:.4f})")
        rows.append(
            {
                "rank": rank,
                "candidate_id": candidate_id,
                "final_score": final_score,
                "criterion_score": fit_score,
                "profile": profile,
                "criterion_breakdown": breakdown,
            }
        )

    markdown_text = "\n".join(lines) + "\n"
    json_payload = {"job_profile_id": job.id, "rankings": rows, "metrics": metrics or {}}

    job_dir = run_dir / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "ranking.md").write_text(markdown_text, encoding="utf-8")
    (job_dir / "ranking.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
