import hashlib

from assessment import score
from models import JevQuestion
from parallel import pmap


# Two candidates are tied when their scores differ by at most TIE_GAP. Only tied candidates are
# compared in pairs.
TIE_GAP = 0.05


# Ask Jev which of two candidates fits better. Returns (winner_id, loser_id, chance of the winner
# from 0.5 to 1.0).
def compare_pair(job, pair, jev, cv_texts, repeat_number=0):
    first_candidate, second_candidate = pair_order(job.id, pair, repeat_number)
    context, question = pair_request(job, cv_texts[first_candidate], cv_texts[second_candidate])
    answers = jev.evaluate(context, [question], stage="pairwise", salt=f"repeat-{repeat_number}")

    answer = answers[0]
    winner_label = answer.value
    probabilities = answer.probabilities
    # For a two-way answer without chances, the confidence is the margin 2p - 1.
    win_probability = (
        probabilities[winner_label]
        if probabilities and winner_label in probabilities
        else (1.0 + answer.confidence) / 2.0
    )
    if winner_label == "A":
        winner, loser = first_candidate, second_candidate
    else:
        winner, loser = second_candidate, first_candidate
    return winner, loser, win_probability


# Decide who is shown first. The order looks random but is always the same when repeated.
def pair_order(role, pair, repeat_number):
    first_candidate, second_candidate = pair
    text = f"{first_candidate}||{second_candidate}||{role}||{repeat_number}"
    hash_number = int(hashlib.md5(text.encode()).hexdigest(), 16)
    if hash_number % 2 == 1:
        return second_candidate, first_candidate
    return first_candidate, second_candidate


# Write the question for Jev: who fits better, candidate A or B?
def pair_request(job, text_a, text_b):
    context = (
        f"ROLE: {job.id}\n\n"
        f"JOB DESCRIPTION:\n{job.raw_text}\n\n"
        f"CANDIDATE A:\n{text_a}\n\n"
        f"CANDIDATE B:\n{text_b}"
    )
    question = JevQuestion(
        key="stronger_fit",
        kind="choice",
        instructions=(
            "Which candidate is the stronger fit for this role? "
            "Consider: experience relevance, evidence quality, requirement coverage (skills, education, seniority), recency, and nice-to-have as a tiebreaker. "
            "Evaluate on evidence only — ignore candidate labels (A/B) and list order."
        ),
        criteria={
            "A": "Candidate A has stronger overall fit for this role",
            "B": "Candidate B has stronger overall fit for this role",
        },
    )
    return context, question


# Group tied candidates by score. Example: [0.8, 0.79, 0.5] with TIE_GAP 0.05 -> [[a, b], [c]].
def group_ties(scores, tolerance):
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    if not ordered:
        return []

    clusters = [[ordered[0]]]
    for candidate_id in ordered[1:]:
        top = clusters[-1][0]
        if scores[top] - scores[candidate_id] <= tolerance:
            clusters[-1].append(candidate_id)
        else:
            clusters.append([candidate_id])
    return clusters


# Example: with clusters [0.80, 0.71] and [0.699], a losing 0.71 must not drop below a winning
# 0.699.
# Keep the final scores of each cluster from passing the next cluster. The order inside a cluster
# stays the same.
# A cluster may leave its original score range by at most a third of the gap to its neighbor.
def keep_inside_cluster(clusters, base_scores, adjusted):
    result = dict(adjusted)
    for position, cluster in enumerate(clusters):
        values = [adjusted[candidate_id] for candidate_id in cluster]
        lowest_score = min(values)
        highest_score = max(values)
        if highest_score == lowest_score:
            continue

        upper_limit = highest_score
        lower_limit = lowest_score
        if position > 0:
            top_base_score = base_scores[cluster[0]]
            gap_above = base_scores[clusters[position - 1][-1]] - top_base_score
            upper_limit = min(highest_score, top_base_score + gap_above / 3)
        if position < len(clusters) - 1:
            bottom_base_score = base_scores[cluster[-1]]
            gap_below = bottom_base_score - base_scores[clusters[position + 1][0]]
            lower_limit = max(lowest_score, bottom_base_score - gap_below / 3)
        if upper_limit == highest_score and lower_limit == lowest_score:
            continue

        for candidate_id in cluster:
            result[candidate_id] = lower_limit + (adjusted[candidate_id] - lowest_score) * (
                upper_limit - lower_limit
            ) / (highest_score - lowest_score)
    return result


# Compare every pair inside one tied group. The winner gets the confidence and the loser gets 1 -
# confidence.
# Also return per_repeat_scores, which is used to check how stable the repeats are.
def rank_cluster(job, cluster, jev, ensemble_repeats, cv_texts, workers=1):
    cluster_scores = {candidate_id: 0.0 for candidate_id in cluster}
    per_repeat_scores = [
        {candidate_id: 0.0 for candidate_id in cluster} for _ in range(ensemble_repeats)
    ]
    pair_winners = {}
    pair_confidences = {}

    # All (pair, repeat) calls are independent, so they run in parallel. The scores are added in
    # order afterwards.
    tasks = [
        ([cluster[first_position], cluster[second_position]], repeat_number)
        for first_position in range(len(cluster))
        for second_position in range(first_position + 1, len(cluster))
        for repeat_number in range(ensemble_repeats)
    ]
    results = pmap(lambda task: compare_pair(job, task[0], jev, cv_texts, task[1]), tasks, workers)

    for (pair, repeat_number), (winner, loser, confidence) in zip(tasks, results):
        cluster_scores[winner] += confidence
        cluster_scores[loser] += 1.0 - confidence
        per_repeat_scores[repeat_number][winner] += confidence
        per_repeat_scores[repeat_number][loser] += 1.0 - confidence
        pair_key = tuple(sorted(pair))
        pair_winners.setdefault(pair_key, []).append(winner)
        pair_confidences.setdefault(pair_key, []).append(confidence)

    return cluster_scores, pair_winners, per_repeat_scores, pair_confidences


# Return the share of pairs with the same winner in every repeat.
def compute_repeat_consistency(all_pair_winners):
    total = 0
    consistent = 0
    for winners in all_pair_winners:
        if len(winners) < 2:
            continue
        total += 1
        if len(set(winners)) == 1:
            consistent += 1
    if total == 0:
        return None
    return consistent / total


def pairwise_adjustments(cluster_scores):
    """Center the cluster's pairwise scores and bound their effect on the ranking."""
    lowest_points = min(cluster_scores.values())
    points_range = max(cluster_scores.values()) - lowest_points
    if points_range == 0:
        return dict.fromkeys(cluster_scores, 0.0)
    return {
        candidate_id: ((points - lowest_points) / points_range - 0.5) * (TIE_GAP / 2)
        for candidate_id, points in cluster_scores.items()
    }


# Make the final ranking of a job: base scores first, then Jev only breaks the ties.
def rank_candidates(job, assessments, jev, ensemble_repeats=1, candidate_texts=None, workers=1):
    candidate_ids = list(assessments)
    if len(candidate_ids) <= 1:
        empty_metrics = {"repeat_consistency": None, "n_repeats": ensemble_repeats}
        return {candidate_id: 1.0 for candidate_id in candidate_ids}, empty_metrics

    base_scores = {candidate_id: score(assessments[candidate_id]) for candidate_id in candidate_ids}

    clusters = group_ties(base_scores, TIE_GAP)

    adjustment = {}
    all_pair_winners = {}
    all_pair_confidences = {}
    per_repeat_finals = [{} for _ in range(ensemble_repeats)]

    for cluster in clusters:
        if len(cluster) == 1:
            adjustment[cluster[0]] = 0.0
            for repeat_final in per_repeat_finals:
                repeat_final[cluster[0]] = base_scores[cluster[0]]
            continue

        cluster_scores, pair_winners, per_repeat_scores, pair_confidences = rank_cluster(
            job, cluster, jev, ensemble_repeats, candidate_texts, workers
        )
        all_pair_winners.update(pair_winners)
        all_pair_confidences.update(pair_confidences)
        adjustment.update(pairwise_adjustments(cluster_scores))
        for repeat_final, repeat_scores in zip(per_repeat_finals, per_repeat_scores):
            for candidate_id, offset in pairwise_adjustments(repeat_scores).items():
                repeat_final[candidate_id] = base_scores[candidate_id] + offset

    adjusted = {
        candidate_id: base_scores[candidate_id] + adjustment[candidate_id]
        for candidate_id in candidate_ids
    }
    final_scores = keep_inside_cluster(clusters, base_scores, adjusted)

    repeat_consistency = None
    per_repeat_rankings = []
    if ensemble_repeats > 1:
        repeat_consistency = compute_repeat_consistency(all_pair_winners.values())
        for repeat_final in per_repeat_finals:
            bounded = keep_inside_cluster(clusters, base_scores, repeat_final)
            per_repeat_rankings.append(sorted(bounded, key=bounded.__getitem__, reverse=True))
    metrics = {
        "repeat_consistency": repeat_consistency,
        "n_repeats": ensemble_repeats,
        "pair_winners": {"||".join(pair): winners for pair, winners in all_pair_winners.items()},
        "pair_confidences": {
            "||".join(pair): probabilities for pair, probabilities in all_pair_confidences.items()
        },
        "per_repeat_rankings": per_repeat_rankings,
    }
    return final_scores, metrics
