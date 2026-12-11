"""Cluster bootstrap by reweighting rows.

Scores on items that belong together (answers to one question, essays by one
writer) are not independent, so a resample has to draw whole clusters. Drawing
a cluster k times is the same as giving each of its rows a weight of k, which
is how the resamples are represented here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["cluster_multipliers", "percentile_interval"]


def cluster_multipliers(clusters, n_boot, seed=0):
    """Return an iterator with one array of row multipliers per bootstrap resample.

    Each resample draws as many clusters as there are, with replacement. A
    row's multiplier is the number of times its cluster was drawn, so a
    statistic computed with the multipliers as weights equals the statistic on
    the resampled rows.

    Args:
        clusters: One cluster label per row. Rows with the same label are
            always drawn together.
        n_boot: Number of resamples.
        seed: Seed for the random number generator.

    Returns:
        An iterator of integer arrays, each with one multiplier per row.
    """
    codes, labels = pd.factorize(np.asarray(clusters), sort=False)
    if (codes < 0).any():
        raise ValueError("cluster labels contain missing values")
    rng = np.random.default_rng(seed)
    n_clusters = len(labels)

    def draw():
        for _ in range(n_boot):
            drawn = rng.integers(0, n_clusters, n_clusters)
            yield np.bincount(drawn, minlength=n_clusters)[codes]

    return draw()


def percentile_interval(draws, level=0.95):
    """Percentile interval from bootstrap draws.

    Args:
        draws: Bootstrap values of a statistic. Draws where the statistic was
            undefined (not a number) are left out.
        level: Coverage of the interval, between 0 and 1.

    Returns:
        A ``(low, high)`` pair. Both are not a number if no draw is defined.
    """
    values = np.asarray(draws, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
