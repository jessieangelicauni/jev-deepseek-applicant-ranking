"""Math helpers that compare two lists of scores."""

import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def spearman(predicted_scores, reference_scores):
    """Measure how similar two rankings are. 1 is the same order and -1 is the opposite."""
    predicted_scores, reference_scores = (
        np.asarray(predicted_scores, dtype=float),
        np.asarray(reference_scores, dtype=float),
    )
    if len(predicted_scores) < 3 or np.ptp(predicted_scores) == 0 or np.ptp(reference_scores) == 0:
        return float("nan")
    return float(stats.spearmanr(predicted_scores, reference_scores)[0])


def kendall_tau(predicted_scores, reference_scores):
    """Measure how many pairs two rankings put in the same order, allowing for ties."""
    predicted_scores, reference_scores = (
        np.asarray(predicted_scores, dtype=float),
        np.asarray(reference_scores, dtype=float),
    )
    if len(predicted_scores) < 3 or np.ptp(predicted_scores) == 0 or np.ptp(reference_scores) == 0:
        return float("nan")
    return float(stats.kendalltau(predicted_scores, reference_scores, variant="b")[0])


# NDCG@k with the reference score as the gain. The predicted order goes from the highest score
# down, and ties keep their order.
def ndcg_at_k(predicted_scores, reference_scores, top_count):
    predicted_scores, reference_scores = (
        np.asarray(predicted_scores, dtype=float),
        np.asarray(reference_scores, dtype=float),
    )
    top_count = min(top_count, len(predicted_scores))
    if top_count == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, top_count + 2))
    ranked_positions = np.argsort(-predicted_scores, kind="stable")[:top_count]
    ideal_scores = np.sort(reference_scores)[::-1][:top_count]
    best_possible_gain = float((ideal_scores * discounts).sum())
    return (
        float((reference_scores[ranked_positions] * discounts).sum() / best_possible_gain)
        if best_possible_gain > 0
        else float("nan")
    )


# Overlap of the predicted top k and the reference top k, divided by k.
def precision_at_k(predicted_scores, reference_scores, top_count):
    predicted_scores, reference_scores = (
        np.asarray(predicted_scores, dtype=float),
        np.asarray(reference_scores, dtype=float),
    )
    top_count = min(top_count, len(predicted_scores))
    if top_count == 0:
        return float("nan")
    predicted_top = set(np.argsort(-predicted_scores, kind="stable")[:top_count].tolist())
    reference_top = set(np.argsort(-reference_scores, kind="stable")[:top_count].tolist())
    return len(predicted_top & reference_top) / top_count


# NDCG@k corrected for chance: (NDCG - random NDCG) / (1 - random NDCG). 0 = same as random, 1 = perfect.
# Nilai harapan DCG peringkat acak = rata-rata gain * jumlah diskon, jadi koreksinya analitik (tanpa simulasi).
def ndcg_chance_corrected(predicted_scores, reference_scores, top_count):
    reference_scores = np.asarray(reference_scores, dtype=float)
    top_count = min(top_count, len(reference_scores))
    if top_count == 0:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, top_count + 2))
    best_possible_gain = float((np.sort(reference_scores)[::-1][:top_count] * discounts).sum())
    if best_possible_gain <= 0:
        return float("nan")
    random_ndcg = float(reference_scores.mean() * discounts.sum() / best_possible_gain)
    if random_ndcg >= 1:
        return float("nan")
    return (ndcg_at_k(predicted_scores, reference_scores, top_count) - random_ndcg) / (
        1 - random_ndcg
    )


# Precision@k terkoreksi peluang: (P@k - k/n) / (1 - k/n). P@k acak = k/n, jadi P@5 pool 9 dan pool 36 baru sebanding setelah ini.
def precision_chance_corrected(predicted_scores, reference_scores, top_count):
    candidate_count = len(predicted_scores)
    top_count = min(top_count, candidate_count)
    if top_count == 0 or top_count >= candidate_count:
        return float("nan")
    random_precision = top_count / candidate_count
    return (precision_at_k(predicted_scores, reference_scores, top_count) - random_precision) / (
        1 - random_precision
    )


METRICS = {
    "spearman": spearman,
    "kendall_tau": kendall_tau,
    "ndcg@5": lambda predicted_scores, reference_scores: ndcg_at_k(
        predicted_scores, reference_scores, 5
    ),
    "ndcg@10": lambda predicted_scores, reference_scores: ndcg_at_k(
        predicted_scores, reference_scores, 10
    ),
    "p@5": lambda predicted_scores, reference_scores: precision_at_k(
        predicted_scores, reference_scores, 5
    ),
    "p@10": lambda predicted_scores, reference_scores: precision_at_k(
        predicted_scores, reference_scores, 10
    ),
    "ndcg@5_cc": lambda predicted_scores, reference_scores: ndcg_chance_corrected(
        predicted_scores, reference_scores, 5
    ),
    "ndcg@10_cc": lambda predicted_scores, reference_scores: ndcg_chance_corrected(
        predicted_scores, reference_scores, 10
    ),
    "p@5_cc": lambda predicted_scores, reference_scores: precision_chance_corrected(
        predicted_scores, reference_scores, 5
    ),
    "p@10_cc": lambda predicted_scores, reference_scores: precision_chance_corrected(
        predicted_scores, reference_scores, 10
    ),
}


# Percentile bootstrap interval of a list of samples.
def percentile_ci(samples, alpha=0.05):
    samples = np.asarray(samples, dtype=float)
    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(samples, 100 * alpha / 2)), float(
        np.percentile(samples, 100 * (1 - alpha / 2))
    )
