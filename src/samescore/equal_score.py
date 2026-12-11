"""Score gaps between groups at equal human scores.

Two items that human raters scored the same should get the same score from a
judge, whichever group their authors belong to. ``equal_score`` measures how
far a judge is from that, and how much of the distance could come from rating
error in the human score itself.

Rating error matters here for a specific reason. A human score measures quality
with error. When two groups differ in average quality, items with the same
observed human score do not have the same expected quality: at a given human
score, an item's expected quality is pulled toward its own group's average, so
the lower-scoring group has lower expected quality at any given human score. A
judge that tracked quality and ignored group membership would still score that
group lower "at equal human scores". The comparison therefore mixes two things,
the judge's own treatment of the group and an artifact of error in the score
used for matching.

``equal_score`` reports the plain comparison and two ways to gauge the
artifact. One compares items at equal expected quality instead, under an
assumed or estimated reliability of the human score (after Kelley's formula
for estimated true scores). The other needs a second human rating: it puts the
second rater in the judge's seat and computes the same gap, which shows what
rating error alone produces when no machine is involved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from samescore import _inputs
from samescore.resample import cluster_multipliers, percentile_interval

__all__ = ["equal_score"]

RAW = "raw gap"
EQUAL = "equal-score gap"
EQUAL_DOUBLE = "equal-score gap, double-rated rows"
SECOND = "second human at equal score"
MINUS = "judge minus second human"
AT = "gap at reliability {:.2f}"
RELIABILITY = "estimated reliability"
AT_ESTIMATE = "gap at estimated reliability"
ZERO = "reliability where the gap is zero"

# the search for the reliability at which the gap vanishes stops here
_LOWEST_RELIABILITY = 0.5


def _share(numerator, denominator):
    """Divide where the denominator is positive; zero elsewhere."""
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def _raw_gap(difference, focal, w):
    """Mean of ``difference`` in the focal group minus its mean in the reference group."""
    weight_f, weight_r = (w * focal).sum(), (w * ~focal).sum()
    if not (weight_f > 0 and weight_r > 0):
        return np.nan
    return (w * focal * difference).sum() / weight_f - (w * ~focal * difference).sum() / weight_r


def _matched_gap(score, focal, cells, n_cells, w):
    """Gap in mean score within cells, focal group minus reference group.

    The gaps are averaged over the focal group's cells.

    Cells that hold only one of the two groups are left out. Returns the gap and
    the share of the focal group's weight that sits in cells with both groups.
    """
    weight_f = np.bincount(cells, weights=w * focal, minlength=n_cells)
    weight_r = np.bincount(cells, weights=w * ~focal, minlength=n_cells)
    both = (weight_f > 0) & (weight_r > 0)
    if not both.any():
        return np.nan, 0.0
    sum_f = np.bincount(cells, weights=w * focal * score, minlength=n_cells)
    sum_r = np.bincount(cells, weights=w * ~focal * score, minlength=n_cells)
    gaps = sum_f[both] / weight_f[both] - sum_r[both] / weight_r[both]
    matched = weight_f[both].sum()
    return (gaps * weight_f[both]).sum() / matched, matched / weight_f.sum()


def _true_score_gap(human, score, focal, strata, n_strata, w, reliability):
    """Gap in score at equal expected true score, focal group minus reference group.

    The error variance of the human score is ``(1 - reliability)`` times its
    total variance. Within each stratum-by-group cell the human score is
    replaced by its expected true score, the cell mean plus the cell's own
    reliability times the deviation from that mean. The score is then regressed
    on the expected true score, stratum effects and a focal-group indicator;
    the coefficient on the indicator is returned.
    """
    total = w.sum()
    if not total > 0:
        return np.nan
    grand_mean = (w * human).sum() / total
    error_variance = (1 - reliability) * (w * (human - grand_mean) ** 2).sum() / total

    cell = strata * 2 + focal
    cell_weight = np.bincount(cell, weights=w, minlength=2 * n_strata)
    cell_mean = _share(np.bincount(cell, weights=w * human, minlength=2 * n_strata), cell_weight)
    deviation = human - cell_mean[cell]
    cell_variance = _share(
        np.bincount(cell, weights=w * deviation**2, minlength=2 * n_strata), cell_weight
    )
    kept = np.clip(1 - _share(np.full_like(cell_variance, error_variance), cell_variance), 0, 1)
    kept[cell_variance <= 0] = 0
    expected = cell_mean[cell] + kept[cell] * deviation

    # take stratum means out of all three variables, then solve the two-variable regression
    stratum_weight = np.bincount(strata, weights=w, minlength=n_strata)

    def within(x):
        means = _share(np.bincount(strata, weights=w * x, minlength=n_strata), stratum_weight)
        return x - means[strata]

    t, g, y = within(expected), within(focal.astype(float)), within(score)
    tt, tg, gg = (w * t * t).sum(), (w * t * g).sum(), (w * g * g).sum()
    determinant = tt * gg - tg**2
    if not determinant > 1e-12 * max(tt * gg, 1e-300):
        return np.nan
    return (tt * (w * g * y).sum() - tg * (w * t * y).sum()) / determinant


def _zero_crossing(gap_at):
    """Reliability between the lowest searched value and 1 at which the gap is zero."""
    low, high = _LOWEST_RELIABILITY, 1.0
    at_low, at_high = gap_at(low), gap_at(high)
    if np.isnan(at_low) or np.isnan(at_high) or at_low * at_high > 0:
        return np.nan
    for _ in range(40):
        middle = (low + high) / 2
        if gap_at(middle) * at_high > 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def equal_score(
    data,
    human,
    judge,
    group,
    *,
    focal,
    reference,
    strata=None,
    human2=None,
    reliability=(1.0, 0.9, 0.8, 0.7),
    cluster=None,
    weight=None,
    n_boot=2000,
    level=0.95,
    seed=0,
):
    """Gap in a judge's scores between two groups at equal human scores.

    All gaps are the focal group minus the reference group, in score points. A
    negative gap means the judge scores the focal group's items lower than the
    reference group's items that human raters scored the same.

    Args:
        data: Table with one row per scored item.
        human: Column with the human score. Items are matched on its exact
            values, so round a continuous score before passing it.
        judge: Column with the judge's score.
        group: Column of group labels.
        focal: Label of the group of interest.
        reference: Label of the group it is compared with.
        strata: Optional column, or list of columns, that comparisons stay
            within: the prompt, the task, the question. Items are then matched
            on stratum and human score.
        human2: Optional column with a second, independent human score.
        reliability: Assumed reliabilities of the human score for the
            sensitivity analysis: the share of the variance of the human score,
            over all the rows used and pooled over groups and strata, that is
            not rating error. ``None`` skips it; the estimated-reliability rows
            below still appear when ``human2`` is given.
        cluster: Optional column naming the unit that is resampled together.
        weight: Optional column of non-negative row weights.
        n_boot: Number of bootstrap resamples.
        level: Coverage of the percentile intervals.
        seed: Seed for the resamples.

    Rows missing a score, a group, a stratum, or a value in the ``cluster`` or
    ``weight`` column are left out.

    Returns:
        A table with the columns ``quantity``, ``estimate``, ``ci_low``,
        ``ci_high``, ``n_focal``, ``n_reference`` and ``matched``. The rows:

        - ``raw gap``: difference between the groups in the mean of judge minus
          human score, with no matching.
        - ``equal-score gap``: difference in mean judge score among items with
          the same human score (and stratum), averaged over the focal group's
          items. ``matched`` is the share of focal items that had a reference
          item to compare with; the rest are left out.
        - ``gap at reliability r``: the gap at equal expected true score if the
          human score had reliability ``r``. At 1.00 this is the regression
          version of the equal-score gap.
        - ``reliability where the gap is zero``: the assumed reliability,
          between 0.5 and 1, at which that gap would vanish. Not a number if it
          does not change sign in that range. No interval is computed.

        With ``human2``:

        - ``equal-score gap, double-rated rows``: the judge's gap on the rows
          that have a second human score.
        - ``second human at equal score``: on those rows, the same gap with the
          second human's score in place of the judge's. It comes from human
          raters only.
        - ``judge minus second human``: the difference between the two.
        - ``estimated reliability``: the reliability of one human score over
          all the rows used, estimated from the disagreement between the two
          human scores. The error variance is taken as half the variance of
          their difference on the double-rated rows. This assumes that the two
          human scores have the same error variance and that second ratings
          were not given because of the first score (for example, only to
          borderline items).
        - ``gap at estimated reliability``: the gap at equal expected true
          score on all the rows used, at that reliability. The reliability is
          estimated again in every resample.
    """
    strata_columns = _inputs.column_list(strata)
    _inputs.check_columns(data, (human, judge, group, human2, cluster, weight, *strata_columns))
    _inputs.check_resampling(n_boot, level)
    grid = [] if reliability is None else [float(r) for r in np.atleast_1d(reliability)]
    if any(not 0 < r <= 1 for r in grid):
        raise ValueError("reliability values must be above 0 and at most 1")
    is_focal, is_reference = _inputs.two_groups(data, group, focal, reference)
    first = _inputs.numeric(data, human)
    judged = _inputs.numeric(data, judge)
    weights = _inputs.row_weights(data, weight)
    clusters = _inputs.cluster_labels(data, cluster)

    used = (is_focal | is_reference) & ~np.isnan(first) & ~np.isnan(judged)
    used &= _inputs.present(data, (cluster, weight, *strata_columns))
    if not (used & is_focal).any() or not (used & is_reference).any():
        raise ValueError("one of the two groups has no rows with both scores")
    stratum, n_strata = _inputs.stratum_codes(data, strata_columns, used)

    rows = np.flatnonzero(used)
    focal_rows = is_focal[rows]
    h, y, w = first[rows], judged[rows], weights[rows]
    units = clusters[rows]
    _inputs.check_weight(w[focal_rows], "the focal group")
    _inputs.check_weight(w[~focal_rows], "the reference group")
    levels = np.unique(h, return_inverse=True)[1]
    n_levels = int(levels.max()) + 1
    cells = stratum * n_levels + levels
    n_cells = n_strata * n_levels

    double = np.zeros(len(rows), dtype=bool)
    if human2 is not None:
        second = _inputs.numeric(data, human2)[rows]
        double = ~np.isnan(second)
        second = np.where(double, second, 0.0)
    _inputs.warn_if_fewest(
        [
            ("", units),
            (" in the focal group", units[focal_rows]),
            (" in the reference group", units[~focal_rows]),
            (" among the double-rated rows", units[double]),
            (" among the focal group's double-rated rows", units[focal_rows & double]),
            (" among the reference group's double-rated rows", units[~focal_rows & double]),
        ]
    )

    def reliability_estimate(w_now):
        """Reliability of one human score over all rows, from the two raters' disagreement."""
        w_double = w_now * double
        if not w_double.sum() > 0:
            return np.nan
        gap = h - second
        mean_gap = (w_double * gap).sum() / w_double.sum()
        error_variance = (w_double * (gap - mean_gap) ** 2).sum() / w_double.sum() / 2
        mean_h = (w_now * h).sum() / w_now.sum()
        variance = (w_now * (h - mean_h) ** 2).sum() / w_now.sum()
        if not variance > 0:
            return np.nan
        return float(np.clip(1 - error_variance / variance, 0.01, 1.0))

    def compute(multipliers):
        w_now = w * multipliers
        values = [_raw_gap(y - h, focal_rows, w_now)]
        values.append(_matched_gap(y, focal_rows, cells, n_cells, w_now)[0])
        for r in grid:
            values.append(_true_score_gap(h, y, focal_rows, stratum, n_strata, w_now, r))
        if double.any():
            w_double = w_now * double
            judge_gap = _matched_gap(y, focal_rows, cells, n_cells, w_double)[0]
            human_gap = _matched_gap(second, focal_rows, cells, n_cells, w_double)[0]
            estimate = reliability_estimate(w_now)
            at_estimate = (
                np.nan
                if np.isnan(estimate)
                else _true_score_gap(h, y, focal_rows, stratum, n_strata, w_now, estimate)
            )
            values += [judge_gap, human_gap, judge_gap - human_gap, estimate, at_estimate]
        return np.array(values, dtype=float)

    estimates = compute(np.ones(len(rows)))
    draws = np.stack([compute(m) for m in cluster_multipliers(units, n_boot, seed)])
    _inputs.warn_if_undefined(estimates, draws)

    names = [RAW, EQUAL] + [AT.format(r) for r in grid]
    if double.any():
        names += [EQUAL_DOUBLE, SECOND, MINUS, RELIABILITY, AT_ESTIMATE]
    on_double = {EQUAL_DOUBLE, SECOND, MINUS}
    share_double = _matched_gap(y, focal_rows, cells, n_cells, w * double)[1]
    shares = {
        EQUAL: _matched_gap(y, focal_rows, cells, n_cells, w)[1],
        EQUAL_DOUBLE: share_double,
        SECOND: share_double,
    }

    records = []
    for k, name in enumerate(names):
        low, high = percentile_interval(draws[:, k], level)
        counted = double if name in on_double else np.ones(len(rows), dtype=bool)
        records.append(
            {
                "quantity": name,
                "estimate": estimates[k],
                "ci_low": low,
                "ci_high": high,
                "n_focal": int((counted & focal_rows).sum()),
                "n_reference": int((counted & ~focal_rows).sum()),
                "matched": shares.get(name, np.nan),
            }
        )
    if grid:
        crossing = _zero_crossing(
            lambda r: _true_score_gap(h, y, focal_rows, stratum, n_strata, w, r)
        )
        records.append(
            {
                "quantity": ZERO,
                "estimate": crossing,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "n_focal": int(focal_rows.sum()),
                "n_reference": int((~focal_rows).sum()),
                "matched": np.nan,
            }
        )

    return pd.DataFrame.from_records(records)
