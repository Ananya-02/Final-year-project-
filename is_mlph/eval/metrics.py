"""Evaluation metrics. A higher score means "more likely a semantic edit".

Thresholds are fitted on VALIDATION benign scores with fit_threshold() and then used unchanged on test.
"""
from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def _clean(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("scores must be finite and not empty")
    return scores


def fit_threshold(benign_val, max_fpr: float = 0.01) -> float:
    """Lowest observed score for which the share of benign scores strictly above it is at most max_fpr.

    Ties are safe: hash distances repeat often, and a score equal to the threshold is not flagged.
    """
    scores = np.sort(_clean(benign_val))
    allowed = int(np.floor(max_fpr * len(scores) + 1e-9))
    return float(scores[len(scores) - 1 - allowed]) if allowed < len(scores) else float("-inf")


def flag_rate(scores, threshold: float) -> float:
    """Share of scores above the threshold: TPR for edits, FPR for benign pairs or distractors."""
    return float((_clean(scores) > threshold).mean())


def auc(negative, positive) -> float:
    negative, positive = _clean(negative), _clean(positive)
    labels = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    return float(roc_auc_score(labels, np.r_[negative, positive]))


def grouped_bootstrap(groups, statistic: Callable[[np.ndarray], float], n: int = 1000, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float, int]:
    """Confidence interval that resamples whole source photos, because pairs of one photo are related.

    statistic receives row numbers (with repeats). Resamples where it raises ValueError or returns a
    value that is not finite are left out. Returns (low, high, resamples used), so this is visible.
    """
    groups = np.asarray(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        chosen = rng.integers(0, len(members), len(members))
        try:
            value = statistic(np.concatenate([members[c] for c in chosen]))
        except ValueError:
            continue
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan"), 0
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high), len(values)


def localization_scores(predicted: np.ndarray, target: np.ndarray) -> dict:
    """Mean IoU and F1 over images. Inputs are boolean [N, H, W]. Every target needs an edited cell."""
    predicted, target = np.asarray(predicted, dtype=bool), np.asarray(target, dtype=bool)
    if predicted.shape != target.shape or not len(target):
        raise ValueError("predicted and target must have the same shape and not be empty")
    if not target.any(axis=(1, 2)).all():
        raise ValueError("every target needs at least one edited cell")
    both = (predicted & target).sum((1, 2))
    union = (predicted | target).sum((1, 2))
    total = predicted.sum((1, 2)) + target.sum((1, 2))
    return {"iou": float((both / union).mean()), "f1": float((2 * both / total).mean()), "n": len(target)}
