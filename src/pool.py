import os

from assessment import mentions
from embedding import embed_phrases, embed_queries, phrases
from models import MIN_SKILL_MATCHES


SIMILARITY_THRESHOLD = 0.70


# The cosine threshold in use: the environment variable if it is set, otherwise
# SIMILARITY_THRESHOLD.
# Every caller reads it here, so they all use the same pool.
def similarity_threshold():
    return float(os.getenv("CANDIDATE_RANKING_POOL_THRESHOLD") or SIMILARITY_THRESHOLD)


# List the rubric labels that match one CV. The caller encodes the labels once per job.
def matched_labels(labels, label_vectors, cv_text, threshold=None):
    threshold = similarity_threshold() if threshold is None else threshold
    matched = {label for label in labels if mentions(cv_text, label)}
    unmatched_positions = [
        position for position, label in enumerate(labels) if label not in matched
    ]
    cv_phrases = sorted(phrases(cv_text))
    if unmatched_positions and cv_phrases:
        similarities = label_vectors[unmatched_positions] @ embed_phrases(cv_phrases).T
        matched |= {
            labels[position]
            for position, best_similarity in zip(unmatched_positions, similarities.max(axis=1))
            if best_similarity >= threshold
        }
    return matched


# A rubric with fewer than min_matches criteria only needs that many matches.
# Pool of one job: the CVs that match enough rubric skills, in input order, cut to max_candidates
# if it is given.
def select_pool(
    rubric, candidates, min_matches=MIN_SKILL_MATCHES, max_candidates=None, threshold=None
):
    threshold = similarity_threshold() if threshold is None else threshold
    labels = [criterion.label for criterion in rubric.evaluation_criteria]
    needed_matches = min(min_matches, len(labels))
    label_vectors = embed_queries(labels)
    pool = [
        candidate
        for candidate in candidates
        if len(matched_labels(labels, label_vectors, candidate.raw_text, threshold))
        >= needed_matches
    ]
    return pool if max_candidates is None else pool[:max_candidates]
