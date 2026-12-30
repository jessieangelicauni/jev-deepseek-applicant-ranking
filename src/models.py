import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field


# Turn a file or folder name into a lowercase slug, such as "Data Scientist" -> "data-scientist".
def slugify(text):
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()


# One criterion taken from a job posting.
class EvaluationCriterion(BaseModel):
    label: str
    instructions: str
    strong: str
    partial: str
    none: str


# What the LLM returns when it makes a rubric: a short reason and the list of criteria.
class JobRubric(BaseModel):
    reasoning: str = Field(min_length=1)
    evaluation_criteria: list[EvaluationCriterion] = Field(default_factory=list)


# One job posting with its criteria.
class JobProfile(BaseModel):
    id: str
    raw_text: str
    technical_skills: list[str] = Field(default_factory=list)
    evaluation_criteria: list[EvaluationCriterion] = Field(default_factory=list)


# One candidate: an id and the text of the CV.
class Candidate(BaseModel):
    id: str
    raw_text: str


# The judgment of one criterion.
class RequirementEvaluation(BaseModel):
    requirement: str
    evidence: str
    evidence_strength: str
    probabilities: dict | None = None


# All judgments for one job and one candidate.
class Assessment(BaseModel):
    job_profile_id: str
    candidate_id: str
    evaluations: list[RequirementEvaluation] = Field(default_factory=list)


# One question for the Jev API.
class JevQuestion(BaseModel):
    key: str
    kind: str
    instructions: str
    criteria: dict


# One answer from Jev, with how sure it is.
class JevAnswer(BaseModel):
    key: str
    kind: str
    value: object
    confidence: float
    probabilities: dict | None = None


# Content of one cache file: the hash of the input and the saved value.
class CacheEntry(BaseModel):
    input_hash: str
    value: dict


# To enter the pool of a job, a CV must match at least 5 skills of its rubric.
MIN_SKILL_MATCHES = 5


# Settings of one pipeline run. Environment variables can change them (see pipeline.load_env).
@dataclass(frozen=True)
class RunConfig:
    jp_dir: Path
    cv_dir: Path
    runs_dir: Path
    rubrics_dir: Path
    max_jps: int | None
    max_candidates: int | None
    deepseek_api_key: str
    deepseek_model: str = "deepseek-flash"
    num_parallel: int = 4
    jev_api_key: str | None = None
    ranking_ensemble_repeats: int = 1
    job_filter: list[str] | None = None
    min_skill_matches: int = MIN_SKILL_MATCHES

    # Build the default settings with paths relative to the project root.
    @classmethod
    def full(cls, project_root):
        return cls(
            jp_dir=project_root / "job-profile",
            cv_dir=project_root / "cv",
            runs_dir=project_root / "runs",
            rubrics_dir=project_root / "rubrics",
            max_jps=None,
            max_candidates=None,
            deepseek_api_key="",
            deepseek_model="deepseek-flash",
            num_parallel=4,
        )
