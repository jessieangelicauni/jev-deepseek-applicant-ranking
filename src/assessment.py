import re

from models import Assessment, JevQuestion, RequirementEvaluation

from embedding import _encode, split_text

WEIGHTS = {"strong": 1.0, "partial": 0.5, "none": 0.0}


# Turn the job criteria into questions for Jev. Each question offers strong, partial, or none.
def make_questions(job):
    questions = []
    for index, criterion in enumerate(job.evaluation_criteria):
        question = JevQuestion(
            key=f"criterion_{index}_evidence_strength",
            kind="choice",
            instructions=criterion.instructions,
            criteria={
                "strong": criterion.strong,
                "partial": criterion.partial,
                "none": criterion.none,
            },
        )
        questions.append(question)
    return questions


MIN_EXPLANATION_WORDS = 5


# True when the text names the skill as a whole word, ignoring upper and lower case. Works for
# "C++" and "Node.js".
def mentions(chunk, skill_name):
    pattern = rf"(?<![A-Za-z0-9]){re.escape(skill_name)}(?![A-Za-z0-9])"
    return re.search(pattern, chunk, re.IGNORECASE) is not None


def denies_experience(chunk, skill_name):
    """Recognize explicit denials tied directly to a mentioned skill."""
    skill = rf"(?<![A-Za-z0-9]){re.escape(skill_name)}(?![A-Za-z0-9])"
    before = (
        r"\b(?:no|zero|without|lack(?:s|ing)?)\s+(?:hands.on\s+|professional\s+|practical\s+)?"
        r"experience\s+(?:with|in|using|of)\s+"
        r"|\b(?:never|have not|has not|had not|haven't|hasn't|did not|didn't)\s+(?:used|use|worked\s+with|work\s+with)\s+"
    )
    after = r"\s*[:=]\s*(?:none|no\s+experience|never\s+used)\b"
    return re.search(rf"(?:{before}){skill}|{skill}{after}", chunk, re.IGNORECASE) is not None


# Find the CV sentence that proves one skill. Only sentences that name the skill are considered,
# so a sentence about another skill (such as SQL for "Python") is never picked. Returns None when
# no sentence names it.
# Nomic only chooses among explaining sentences that name the skill. Short list items are used when
# there are none.
def find_evidence(candidate, skill_name):
    sentences_with_skill = [
        sentence
        for sentence in split_text(candidate.raw_text)
        if mentions(sentence, skill_name) and not denies_experience(sentence, skill_name)
    ]
    if not sentences_with_skill:
        return None

    long_sentences = [
        sentence
        for sentence in sentences_with_skill
        if len(sentence.split()) >= MIN_EXPLANATION_WORDS
    ]
    sentences_to_compare = long_sentences or sentences_with_skill
    if len(sentences_to_compare) == 1:
        return sentences_to_compare[0]

    skill_vector = _encode([f"experience using {skill_name}"], prefix="search_query")
    similarities = (skill_vector @ _encode(sentences_to_compare, prefix="search_document").T)[0]
    return sentences_to_compare[int(similarities.argmax())]


# Build an Assessment from Jev's answers: the judgment of every skill for one job and one
# candidate.
def make_assessment(answers, job, candidate, *, include_evidence=True):
    answers_by_key = {answer.key: answer for answer in answers}

    evaluations = []
    for index, criterion in enumerate(job.evaluation_criteria):
        answer = answers_by_key.get(f"criterion_{index}_evidence_strength")
        if answer is None:
            continue

        evidence = None
        if include_evidence and answer.value != "none":
            evidence = find_evidence(candidate, criterion.label)

        evaluations.append(
            RequirementEvaluation(
                requirement=criterion.label,
                evidence=evidence or "",
                evidence_strength=answer.value,
                probabilities=answer.probabilities,
            )
        )

    return Assessment(
        job_profile_id=job.id,
        candidate_id=candidate.id,
        evaluations=evaluations,
    )


# Ask Jev to judge one CV against every criterion of a job.
def assess(job, candidate, jev, *, include_evidence=True):
    questions = make_questions(job)
    answers = jev.evaluate(candidate.raw_text, questions, stage="assessment")
    return make_assessment(answers, job, candidate, include_evidence=include_evidence)


# Score one judgment: strong=1.0, partial=0.5, none=0.0, or the average over the label chances when
# we have them.
def weighted_strength(evaluation):
    if evaluation.probabilities:
        total = 0.0
        for label, probability in evaluation.probabilities.items():
            total += WEIGHTS.get(label, 0.0) * probability
        return total
    return WEIGHTS[evaluation.evidence_strength]


# Average all judgments of a candidate into one score from 0.0 to 1.0. Higher means a better match.
def score(assessment):
    if not assessment.evaluations:
        return 0.0
    total = 0.0
    for evaluation in assessment.evaluations:
        total += weighted_strength(evaluation)
    return total / len(assessment.evaluations)


# Return the chances of the three labels. Without saved chances, the chosen label gets 1.
def label_probs(evaluation):
    if evaluation.probabilities:
        return {label: float(evaluation.probabilities.get(label, 0.0)) for label in WEIGHTS}
    return {label: 1.0 if label == evaluation.evidence_strength else 0.0 for label in WEIGHTS}


# Candidate profile: the average P(strong), P(partial), and P(none) over all criteria. They add up
# to 1.
def score_profile(assessment):
    if not assessment.evaluations:
        return {label: 0.0 for label in WEIGHTS}
    distributions = [label_probs(evaluation) for evaluation in assessment.evaluations]
    return {
        label: sum(distribution[label] for distribution in distributions) / len(distributions)
        for label in WEIGHTS
    }


# Show how much each criterion adds to a candidate's score. Used in the ranking output and the
# analysis.
def score_breakdown(assessment):
    rows = []
    for evaluation in assessment.evaluations:
        rows.append(
            {
                "requirement": evaluation.requirement,
                "evidence_strength": evaluation.evidence_strength,
                "weight": WEIGHTS[evaluation.evidence_strength],
                "expected_strength": weighted_strength(evaluation),
                "probabilities": evaluation.probabilities,
            }
        )
    return rows
