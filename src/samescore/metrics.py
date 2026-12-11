"""Agreement statistics for two sets of scores on the same items.

Every function takes two equal-length arrays of numeric scores and optional
non-negative weights. A weight of 2 counts an item twice, so whole-number
weights give the same answer as repeating rows. The bootstrap in this package
relies on that: a resample is just another set of weights.

The functions are symmetric in the two arrays, except ``mean_difference`` and
``standardized_difference``, which report the second minus the first.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "adjacent_agreement",
    "cohen_kappa",
    "exact_agreement",
    "mean_difference",
    "pearson",
    "quadratic_kappa",
    "rmse",
    "standardized_difference",
]


def _clean(first, second, weights):
    """Return scores and weights as float arrays after checking them."""
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("the two score arrays must be one-dimensional and the same length")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("scores contain missing values; drop those rows first")
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("scores must be finite")
    if weights is None:
        return a, b, np.ones_like(a)
    w = np.asarray(weights, dtype=float)
    if w.shape != a.shape:
        raise ValueError("weights must have the same length as the scores")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite, non-negative numbers")
    return a, b, w


def _mean(x, w):
    total = w.sum()
    return (w * x).sum() / total if total > 0 else np.nan


def _exact(a, b, w):
    return float(_mean(a == b, w))


def _adjacent(a, b, w, tolerance=1.0):
    # the small margin keeps 2.1 - 1.1 from failing a tolerance of 1
    return float(_mean(np.abs(a - b) <= tolerance + 1e-9, w))


def _kappa(a, b, w):
    total = w.sum()
    if total <= 0:
        return np.nan
    values, codes = np.unique(np.concatenate([a, b]), return_inverse=True)
    share_a = np.bincount(codes[: len(a)], weights=w, minlength=len(values)) / total
    share_b = np.bincount(codes[len(a) :], weights=w, minlength=len(values)) / total
    observed = (w * (a == b)).sum() / total
    expected = (share_a * share_b).sum()
    if expected >= 1:
        return np.nan
    return float((observed - expected) / (1 - expected))


def _qwk(a, b, w):
    mean_a, mean_b = _mean(a, w), _mean(b, w)
    var_a, var_b = _mean((a - mean_a) ** 2, w), _mean((b - mean_b) ** 2, w)
    # squared difference expected if the two sets of scores were paired at random
    chance = var_a + var_b + (mean_a - mean_b) ** 2
    if not chance > 0:
        return np.nan
    return float(1 - _mean((a - b) ** 2, w) / chance)


def _pearson(a, b, w):
    mean_a, mean_b = _mean(a, w), _mean(b, w)
    var_a, var_b = _mean((a - mean_a) ** 2, w), _mean((b - mean_b) ** 2, w)
    if not (var_a > 0 and var_b > 0):
        return np.nan
    return float(_mean((a - mean_a) * (b - mean_b), w) / np.sqrt(var_a * var_b))


def _mean_diff(a, b, w):
    return float(_mean(b - a, w))


def _rmse(a, b, w):
    return float(np.sqrt(_mean((a - b) ** 2, w)))


def _smd(a, b, w):
    mean_a, mean_b = _mean(a, w), _mean(b, w)
    pooled = (_mean((a - mean_a) ** 2, w) + _mean((b - mean_b) ** 2, w)) / 2
    if not pooled > 0:
        return np.nan
    return float((mean_b - mean_a) / np.sqrt(pooled))


def exact_agreement(first, second, weights=None):
    """Share of items where the two scores are identical.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        weights: Optional non-negative weight per item.

    Returns:
        A number between 0 and 1.
    """
    return _exact(*_clean(first, second, weights))


def adjacent_agreement(first, second, tolerance=1.0, weights=None):
    """Share of items where the two scores differ by at most ``tolerance``.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        tolerance: Largest difference that still counts as agreement. Use 1 for
            whole-point scales and 0.5 for half-point scales.
        weights: Optional non-negative weight per item.

    Returns:
        A number between 0 and 1.
    """
    return _adjacent(*_clean(first, second, weights), tolerance=tolerance)


def cohen_kappa(first, second, weights=None):
    """Cohen's kappa: exact agreement beyond what the score distributions give by chance.

    Every disagreement counts the same, however far apart the two scores are.
    For ordered scales ``quadratic_kappa`` is usually the better choice.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        weights: Optional non-negative weight per item.

    Returns:
        Kappa, at most 1. Not a number when both raters give one and the same
        score to every item.
    """
    return _kappa(*_clean(first, second, weights))


def quadratic_kappa(first, second, weights=None):
    """Quadratic weighted kappa (QWK) for ordered, numeric scores.

    A disagreement is penalized by the squared distance between the two scores.
    Computed as one minus the mean squared difference, divided by the mean
    squared difference expected if the two sets of scores were paired at
    random. Distances use the score values themselves, so half-point scales and
    scales with unused points need no special handling. With whole-number
    scores this matches the usual confusion-matrix formula.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        weights: Optional non-negative weight per item.

    Returns:
        QWK, at most 1. Not a number when every score is the same.
    """
    return _qwk(*_clean(first, second, weights))


def pearson(first, second, weights=None):
    """Pearson correlation between the two sets of scores.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        weights: Optional non-negative weight per item.

    Returns:
        The correlation. Not a number when either rater gives a constant score.
    """
    return _pearson(*_clean(first, second, weights))


def mean_difference(first, second, weights=None):
    """Mean of the second scores minus the first.

    Args:
        first: Scores from the reference rater.
        second: Scores from the rater being compared.
        weights: Optional non-negative weight per item.

    Returns:
        The mean difference in score points. Positive when the second rater
        scores higher on average.
    """
    return _mean_diff(*_clean(first, second, weights))


def rmse(first, second, weights=None):
    """Root mean squared difference between the two sets of scores.

    Args:
        first: Scores from one rater.
        second: Scores from the other rater, in the same item order.
        weights: Optional non-negative weight per item.

    Returns:
        The root mean squared difference in score points.
    """
    return _rmse(*_clean(first, second, weights))


def standardized_difference(first, second, weights=None):
    """Mean difference (second minus first) in pooled standard deviation units.

    Williamson, Xi and Breyer (2012) suggest reviewing an automated scoring
    system when this exceeds 0.15 in absolute value.

    Args:
        first: Scores from the reference rater.
        second: Scores from the rater being compared.
        weights: Optional non-negative weight per item.

    Returns:
        The standardized mean difference. Not a number when every score is the
        same.
    """
    return _smd(*_clean(first, second, weights))
