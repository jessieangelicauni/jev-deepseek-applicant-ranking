import json

from api_cache import cached_chat
from models import JobProfile, JobRubric

_JOB_SYSTEM = """\
Extract an evaluation rubric from this job posting for scoring candidate CVs.

One entry per concrete technical skill, tool, language, or framework. Rules:
- Each label must be exactly ONE skill (e.g. "Python", "Kubernetes") — never a bundle or category
- Split bundles: "Python or Java" → two entries; "AWS (EC2, EBS, S3)" → one per service
- Replace categories: "cloud-native technologies" → the specific skills named or implied (e.g. Docker, Kubernetes)

For each entry:
- label: canonical skill name, 1–3 words
- instructions: role-specific guidance for judging this skill in a CV
- strong / partial / none: calibrated to this role's seniority — do not reuse text across entries

Output reasoning first (max 3 sentences on anything non-obvious about this posting), then evaluation_criteria.

Return JSON with this schema: {"reasoning":"...","evaluation_criteria":[{"label":"...","instructions":"...","strong":"...","partial":"...","none":"..."}]}"""


# Ask the LLM to make a rubric from a job posting. Each criterion has a skill label and a guide for
# strong, partial, and none.
def extract_criteria(job, client, model_name):
    completion = cached_chat(
        client,
        "rubric_extraction",
        model=model_name,
        messages=[
            {"role": "system", "content": _JOB_SYSTEM},
            {"role": "user", "content": f"Job Posting:\n{job.raw_text}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    answer = json.loads(completion.choices[0].message.content)
    rubric = JobRubric.model_validate(answer)
    evaluation_criteria = rubric.evaluation_criteria

    technical_skills = []
    seen_skills = set()
    for criterion in evaluation_criteria:
        normalized = criterion.label.strip().lower()
        if normalized not in seen_skills:
            seen_skills.add(normalized)
            technical_skills.append(criterion.label)

    return JobProfile(
        id=job.id,
        raw_text=job.raw_text,
        technical_skills=technical_skills,
        evaluation_criteria=evaluation_criteria,
    )
