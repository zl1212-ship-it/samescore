"""Decisions at a cutoff: whom does the judge fail or pass differently?

Scores often feed a decision: pass or fail, admit or reject, flag or let
through. ``decisions`` turns the human score and the judge's score into
decisions at a cutoff and compares two groups on how often the judge's decision
departs from the human one.

A gap between the groups in those rates has two main sources. Items that pass
close to the cutoff are easier to fail than items that pass well above it, so
a group whose passing items sit closer to the cutoff tends to be failed more
often by a second scorer, with no different treatment involved. The other
source is a different rate for the two groups among items with the same human
score. The function splits the gap into these parts, and into a third that
comes from focal items with no reference item at the same human score, if
there are any. The part at equal human scores is subject to the rating-error
artifact described in ``samescore.equal_score``; with a second human rating,
the same rates are computed with the second human in the judge's seat for
comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from samescore import _inputs
from samescore.resample import cluster_multipliers, percentile_interval

__all__ = ["decisions"]

HUMAN_PASS = "passed by the human"
JUDGE_PASS = "passed by the judge"
FAIL = "judge fails a human pass"
PASS = "judge passes a human fail"
MIX = "{}: from the mix of human scores"
EQUAL = "{}: at equal human scores"
UNMATCHED = "{}: focal items with no match"
DOUBLE = "{}, double-rated rows"
SECOND_FAIL = "second human fails a human pass"
SECOND_PASS = "second human passes a human fail"
MINUS = "{}: judge minus second human"


def _rates(event, among, focal, w):
    """Share of ``among`` rows with ``event``, for the focal and the reference group."""
    weight_f, weight_r = (w * among * focal).sum(), (w * among * ~focal).sum()
    rate_f = (w * among * focal * event).sum() / weight_f if weight_f > 0 else np.nan
    rate_r = (w * among * ~focal * event).sum() / weight_r if weight_r > 0 else np.nan
    return rate_f, rate_r


def _split(event, among, focal, cells, n_cells, w):
    """Split the gap in the rate of ``event`` (focal minus reference group) into three parts.

    A cell is a stratum and human score. Matched cells hold rows of both groups.

    - mix: the reference group's rate at the focal group's mix of matched
      cells, minus the reference group's overall rate.
    - equal: the focal group's rate in matched cells minus that same rate at
      the focal mix, that is, the difference in rates within matched cells,
      averaged over the focal group's rows in them.
    - unmatched: the focal group's overall rate minus its rate in matched cells.

    The three parts add up to the gap.
    """
    weight_f = np.bincount(cells, weights=w * among * focal, minlength=n_cells)
    weight_r = np.bincount(cells, weights=w * among * ~focal, minlength=n_cells)
    both = (weight_f > 0) & (weight_r > 0)
    if not both.any():
        return np.nan, np.nan, np.nan
    event_f = np.bincount(cells, weights=w * among * focal * event, minlength=n_cells)
    event_r = np.bincount(cells, weights=w * among * ~focal * event, minlength=n_cells)
    rate_f, rate_r = event_f.sum() / weight_f.sum(), event_r.sum() / weight_r.sum()
    matched = weight_f[both].sum()
    rate_f_matched = event_f[both].sum() / matched
    at_focal_mix = (weight_f[both] * event_r[both] / weight_r[both]).sum() / matched
    return at_focal_mix - rate_r, rate_f_matched - at_focal_mix, rate_f - rate_f_matched


def decisions(
    data,
    human,
    judge,
    group,
    *,
    focal,
    reference,
    cutoff,
    judge_cutoff=None,
    strata=None,
    human2=None,
    cluster=None,
    weight=None,
    n_boot=2000,
    level=0.95,
    seed=0,
):
    """Compare two groups on the judge's decisions at a cutoff.

    A score at or above the cutoff is a pass. Differences are the focal group
    minus the reference group.

    Args:
        data: Table with one row per scored item.
        human: Column with the human score.
        judge: Column with the judge's score.
        group: Column of group labels.
        focal: Label of the group of interest.
        reference: Label of the group it is compared with.
        cutoff: Lowest human score that passes.
        judge_cutoff: Lowest judge score that passes, if different. A judge
            that gives fractional scores on a whole-point scale is often
            rounded first; passing ``cutoff - 0.5`` does the same.
        strata: Optional column, or list of columns. The split of a gap then
            compares items with the same stratum and human score.
        human2: Optional column with a second, independent human score.
        cluster: Optional column naming the unit that is resampled together.
        weight: Optional column of non-negative row weights.
        n_boot: Number of bootstrap resamples.
        level: Coverage of the percentile intervals.
        seed: Seed for the resamples.

    Rows missing a score, a group, a stratum, or a value in the ``cluster`` or
    ``weight`` column are left out.

    Returns:
        A table with the columns ``quantity``, ``focal``, ``reference``,
        ``difference``, ``ci_low``, ``ci_high`` (the interval of the
        difference), ``n_focal`` and ``n_reference`` (rows the rates are
        computed on). The rows:

        - ``passed by the human`` and ``passed by the judge``: pass rates.
        - ``judge fails a human pass``: among items the human passed, the share
          the judge fails. ``judge passes a human fail`` is the reverse.
        - ``...: from the mix of human scores``, ``...: at equal human scores``
          and ``...: focal items with no match``: the parts of that difference,
          which add up to it. The first is what the difference would be if the
          focal group had the reference group's rate at each human score (and
          stratum). The second is the difference in rates among items with the
          same human score (and stratum). The third comes from focal items for
          which no reference item has the same human score (and stratum); it
          is zero when every focal item has a match.

        With ``human2``, on the rows that have it:

        - ``..., double-rated rows``: the judge's rates on those rows.
        - ``second human fails a human pass`` and ``second human passes a human
          fail``: the same rates with the second human's decision in place of
          the judge's.
        - ``...: judge minus second human``: the judge's difference between the
          groups minus the second human's.
    """
    strata_columns = _inputs.column_list(strata)
    _inputs.check_columns(data, (human, judge, group, human2, cluster, weight, *strata_columns))
    _inputs.check_resampling(n_boot, level)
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
    h, w = first[rows], weights[rows]
    units = clusters[rows]
    _inputs.check_weight(w[focal_rows], "the focal group")
    _inputs.check_weight(w[~focal_rows], "the reference group")
    levels = np.unique(h, return_inverse=True)[1]
    n_levels = int(levels.max()) + 1
    cells, n_cells = stratum * n_levels + levels, n_strata * n_levels

    everyone = np.ones(len(rows), dtype=bool)
    human_pass = h >= cutoff
    judge_pass = judged[rows] >= (cutoff if judge_cutoff is None else judge_cutoff)
    double = np.zeros(len(rows), dtype=bool)
    if human2 is not None:
        second = _inputs.numeric(data, human2)[rows]
        double = ~np.isnan(second)
        second_pass = np.where(double, second, cutoff) >= cutoff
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

    # name, event, rows it is a share of, rows it is restricted to
    rates = [
        (HUMAN_PASS, human_pass, everyone, everyone),
        (JUDGE_PASS, judge_pass, everyone, everyone),
        (FAIL, ~judge_pass, human_pass, everyone),
        (PASS, judge_pass, ~human_pass, everyone),
    ]
    if double.any():
        rates += [
            (DOUBLE.format(FAIL), ~judge_pass, human_pass, double),
            (SECOND_FAIL, ~second_pass, human_pass, double),
            (DOUBLE.format(PASS), judge_pass, ~human_pass, double),
            (SECOND_PASS, second_pass, ~human_pass, double),
        ]
    splits = [(FAIL, ~judge_pass, human_pass), (PASS, judge_pass, ~human_pass)]

    def compute(multipliers):
        w_now = w * multipliers
        values = []
        for _, event, among, kept in rates:
            values.extend(_rates(event, among & kept, focal_rows, w_now))
        for _, event, among in splits:
            values.extend(_split(event, among, focal_rows, cells, n_cells, w_now))
        return np.array(values, dtype=float)

    estimates = compute(np.ones(len(rows)))
    draws = np.stack([compute(m) for m in cluster_multipliers(units, n_boot, seed)])
    _inputs.warn_if_undefined(estimates, draws)

    records = {}

    def record(name, focal_rate, reference_rate, difference, difference_draws, counted):
        low, high = percentile_interval(difference_draws, level)
        records[name] = {
            "quantity": name,
            "focal": focal_rate,
            "reference": reference_rate,
            "difference": difference,
            "ci_low": low,
            "ci_high": high,
            "n_focal": int((counted & focal_rows).sum()),
            "n_reference": int((counted & ~focal_rows).sum()),
        }

    gaps = {}
    for k, (name, _, among, kept) in enumerate(rates):
        rate_f, rate_r = estimates[2 * k], estimates[2 * k + 1]
        gaps[name] = (rate_f - rate_r, draws[:, 2 * k] - draws[:, 2 * k + 1], among & kept)
        record(name, rate_f, rate_r, *gaps[name])
    start = 2 * len(rates)
    for k, (name, _, among) in enumerate(splits):
        for part, label in enumerate((MIX, EQUAL, UNMATCHED)):
            column = start + 3 * k + part
            record(label.format(name), np.nan, np.nan, estimates[column], draws[:, column], among)
    if double.any():
        for name, second_name in ((FAIL, SECOND_FAIL), (PASS, SECOND_PASS)):
            judge_gap, judge_draws, counted = gaps[DOUBLE.format(name)]
            human_gap, human_draws, _ = gaps[second_name]
            record(
                MINUS.format(name),
                np.nan,
                np.nan,
                judge_gap - human_gap,
                judge_draws - human_draws,
                counted,
            )

    order = [HUMAN_PASS, JUDGE_PASS]
    for name, second_name in ((FAIL, SECOND_FAIL), (PASS, SECOND_PASS)):
        order += [name, MIX.format(name), EQUAL.format(name), UNMATCHED.format(name)]
        if double.any():
            order += [DOUBLE.format(name), second_name, MINUS.format(name)]
    return pd.DataFrame.from_records([records[name] for name in order])
