"""How closely a judge's scores match human scores.

``agreement`` answers two questions. How well do the judge's scores agree with
a human rater's? And, where a second human rating exists, is that better or
worse than two human raters agree with each other?
"""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import pandas as pd

from samescore import _inputs
from samescore import metrics as _metrics
from samescore.resample import cluster_multipliers, percentile_interval

__all__ = ["agreement"]

DEFAULT_METRICS = ("exact", "qwk", "pearson", "mean_diff")

JUDGE = "judge vs human"
JUDGE_DOUBLE = "judge vs human, double-rated rows"
HUMANS = "human vs human2"
DIFFERENCE = "difference"

_KERNELS = {
    "exact": _metrics._exact,
    "adjacent": _metrics._adjacent,
    "kappa": _metrics._kappa,
    "qwk": _metrics._qwk,
    "pearson": _metrics._pearson,
    "mean_diff": _metrics._mean_diff,
    "rmse": _metrics._rmse,
    "smd": _metrics._smd,
}


def _group_masks(data, by):
    """Return (label, row mask) pairs: one per group, or a single pair for all rows."""
    if by is None:
        return [(None, np.ones(len(data), dtype=bool))]
    labels = data[by]
    values = list(pd.unique(labels.dropna()))
    try:
        values = sorted(values)
    except TypeError:
        pass  # mixed label types: keep the order of first appearance
    return [(value, (labels == value).to_numpy(dtype=bool, na_value=False)) for value in values]


def agreement(
    data,
    human,
    judge,
    *,
    human2=None,
    by=None,
    cluster=None,
    weight=None,
    metrics=DEFAULT_METRICS,
    tolerance=1.0,
    n_boot=2000,
    level=0.95,
    seed=0,
):
    """Agreement between a judge's scores and human scores, with bootstrap intervals.

    Rows missing the human or the judge score, or a value in the ``by``,
    ``cluster`` or ``weight`` column, are left out. If ``human2`` is given, the
    rows that also have a second human rating are used for a benchmark: the
    judge's agreement with the first human is set against the second human's
    agreement with the first human, on the same rows and the same resamples.
    For that comparison to be fair, ``human`` and ``human2`` should each be one
    rater's score, not an average or a resolved score.

    Args:
        data: Table with one row per scored item.
        human: Column with the human score.
        judge: Column with the judge's score, on the same scale.
        human2: Optional column with a second, independent human score.
        by: Optional column of group labels. The table then has one block of
            rows per group.
        cluster: Optional column naming the unit that is resampled together,
            for example the question or the writer. By default every row is
            its own unit.
        weight: Optional column of non-negative row weights.
        metrics: Names of the statistics to report. Available: ``exact``,
            ``adjacent``, ``kappa``, ``qwk``, ``pearson``, ``mean_diff``,
            ``rmse`` and ``smd``. See ``samescore.metrics`` for definitions.
        tolerance: Largest score difference that ``adjacent`` counts as
            agreement.
        n_boot: Number of bootstrap resamples.
        level: Coverage of the percentile intervals.
        seed: Seed for the resamples. The same seed gives the same table.

    Returns:
        A table with the columns ``comparison``, ``metric``, ``estimate``,
        ``ci_low``, ``ci_high`` and ``n`` (rows used), preceded by ``group``
        when ``by`` is given. ``comparison`` is one of:

        - ``judge vs human``: all rows with both scores.
        - ``judge vs human, double-rated rows``: the same, on rows that also
          have ``human2``.
        - ``human vs human2``: the two human raters, on those rows.
        - ``difference``: the judge on the double-rated rows minus
          ``human vs human2``. For ``exact``, ``kappa``, ``qwk`` and
          ``pearson``, a negative value means the judge agrees with a human
          rater less than a second human rater does.

        ``mean_diff`` and ``smd`` are the judge (or the second human) minus the
        first human.
    """
    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    unknown = [name for name in metrics if name not in _KERNELS]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; choose from {sorted(_KERNELS)}")
    _inputs.check_columns(data, (human, judge, human2, by, cluster, weight))
    _inputs.check_resampling(n_boot, level)

    first = _inputs.numeric(data, human)
    judged = _inputs.numeric(data, judge)
    second = _inputs.numeric(data, human2) if human2 is not None else None
    weights = _inputs.row_weights(data, weight)
    clusters = _inputs.cluster_labels(data, cluster)

    rated = ~np.isnan(first) & ~np.isnan(judged) & _inputs.present(data, (cluster, weight))
    if not rated.any():
        raise ValueError("no rows have a human score, a judge score and the other values needed")
    groups = _group_masks(data, by)
    if not groups:
        raise ValueError(f"column {by!r} has no group labels")

    # one block per comparison (and group): the two score arrays, weights and rows used
    blocks, subsets, empty = [], [], []
    for label, in_group in groups:
        named = "" if by is None else f" in group {label!r}"
        rows = np.flatnonzero(rated & in_group)
        if not len(rows):
            empty.append(label)
            continue
        _inputs.check_weight(weights[rows], f"the judge{named}")
        blocks.append((label, JUDGE, first[rows], judged[rows], weights[rows], rows))
        subsets.append((named, clusters[rows]))
        if second is not None:
            rows = np.flatnonzero(rated & in_group & ~np.isnan(second))
            if not len(rows):
                continue
            _inputs.check_weight(weights[rows], f"the double-rated rows{named}")
            blocks.append((label, JUDGE_DOUBLE, first[rows], judged[rows], weights[rows], rows))
            blocks.append((label, HUMANS, first[rows], second[rows], weights[rows], rows))
            subsets.append((f" among the double-rated rows{named}", clusters[rows]))
    if not blocks:
        raise ValueError(f"no rows with a label in {by!r} have both scores")
    if empty:
        warnings.warn(f"groups left out, with no rows that have both scores: {empty}", stacklevel=2)
    _inputs.warn_if_fewest(subsets)

    kernels = [
        partial(_KERNELS[name], tolerance=tolerance) if name == "adjacent" else _KERNELS[name]
        for name in metrics
    ]

    def compute(multipliers):
        values = np.empty((len(blocks), len(kernels)))
        for i, (_, _, a, b, w, rows) in enumerate(blocks):
            resampled = w * multipliers[rows]
            for k, kernel in enumerate(kernels):
                values[i, k] = kernel(a, b, resampled)
        return values

    # resample only the units that hold rows in the analysis
    in_a_group = np.zeros(len(data), dtype=bool)
    for _, in_group in groups:
        in_a_group |= in_group
    used = np.flatnonzero(rated & in_a_group)
    full = np.zeros(len(data))

    def spread(multipliers):
        full[used] = multipliers
        return full

    estimates = compute(np.ones(len(data)))
    draws = np.stack(
        [compute(spread(m)) for m in cluster_multipliers(clusters[used], n_boot, seed)]
    )
    _inputs.warn_if_undefined(estimates, draws)

    records = []
    for i, (label, comparison, _, _, _, rows) in enumerate(blocks):
        for k, name in enumerate(metrics):
            low, high = percentile_interval(draws[:, i, k], level)
            records.append((label, comparison, name, estimates[i, k], low, high, len(rows)))
        if comparison == HUMANS:
            # the judge's block on the same rows sits just before this one
            for k, name in enumerate(metrics):
                low, high = percentile_interval(draws[:, i - 1, k] - draws[:, i, k], level)
                gap = estimates[i - 1, k] - estimates[i, k]
                records.append((label, DIFFERENCE, name, gap, low, high, len(rows)))

    table = pd.DataFrame(
        records,
        columns=["group", "comparison", "metric", "estimate", "ci_low", "ci_high", "n"],
    )
    return table if by is not None else table.drop(columns="group")
