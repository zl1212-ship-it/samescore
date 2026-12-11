"""Swap tests: does a detail that should not matter move the score?

Take the same item in two versions that differ in one detail, such as the name
on it, the order in which two answers are shown, or who is said to have written
it. Have the judge score the versions. Because nothing else differs, a
consistent difference in scores is the effect of that detail on the judge.

Two designs are supported. In the paired design every item is scored in both
versions. In the unpaired design each item is scored in one version, chosen at
random; ``assign`` draws that choice, and it halves the number of scoring
calls. Either way ``swap_test`` reports the effect with a bootstrap interval
and a p-value from exchanging version labels. In the unpaired design the
exchanges mirror the random assignment. In the paired design they rest on an
assumption: if the detail made no difference, the two scorings of an item
would be interchangeable. That holds when both versions are scored under the
same settings, in random or interleaved order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from samescore import _inputs
from samescore.resample import cluster_multipliers, percentile_interval

__all__ = ["assign", "swap_test"]

MEAN = "mean score, {}"
EFFECT = "effect ({} minus {})"
CHANGED = "share of items whose score changed"
HIGHER = "share scored higher as {}"
LOWER = "share scored lower as {}"

# largest number of cells in one batch of sign flips
_BATCH = 5_000_000


def assign(data, versions=("a", "b"), *, block=None, seed=0):
    """Assign each row at random to one version, in equal numbers within blocks.

    Args:
        data: Table with one row per item.
        versions: Labels of the versions to assign.
        block: Optional column. Rows are randomized separately within each of
            its values, so every block gets the versions in equal numbers (up
            to one row when the block size is not a multiple of the number of
            versions).
        seed: Seed for the random number generator. The same seed gives the
            same assignment.

    Returns:
        A series of version labels with the index of ``data``, named
        ``version``.
    """
    versions = list(versions)
    if len(versions) < 2 or len(set(versions)) != len(versions):
        raise ValueError("versions must be two or more different labels")
    _inputs.check_columns(data, (block,))
    if block is None:
        blocks = np.zeros(len(data), dtype=int)
    else:
        blocks = pd.factorize(data[block])[0]
        if (blocks < 0).any():
            raise ValueError(f"column {block!r} has missing values")

    rng = np.random.default_rng(seed)
    labels = np.empty(len(data), dtype=object)
    for code in np.unique(blocks):
        rows = rng.permutation(np.flatnonzero(blocks == code))
        # a random starting point, so that a leftover row does not always get the first version
        start = rng.integers(len(versions))
        for position, row in enumerate(rows):
            labels[row] = versions[(start + position) % len(versions)]
    return pd.Series(labels, index=data.index, name="version")


def _mean(values, w):
    total = w.sum()
    return (w * values).sum() / total if total > 0 else np.nan


def _blocked_difference(score, changed, blocks, n_blocks, w):
    """Changed minus baseline mean within blocks, averaged with the block sizes."""
    weight_1 = np.bincount(blocks, weights=w * changed, minlength=n_blocks)
    weight_0 = np.bincount(blocks, weights=w * ~changed, minlength=n_blocks)
    both = (weight_1 > 0) & (weight_0 > 0)
    if not both.any():
        return np.nan
    sum_1 = np.bincount(blocks, weights=w * changed * score, minlength=n_blocks)
    sum_0 = np.bincount(blocks, weights=w * ~changed * score, minlength=n_blocks)
    size = weight_1[both] + weight_0[both]
    gaps = sum_1[both] / weight_1[both] - sum_0[both] / weight_0[both]
    return (gaps * size).sum() / size.sum()


def _sign_flip_p(differences, n_perm, rng):
    """Two-sided p-value for a mean paired difference, flipping the sign of each pair."""
    observed = abs(differences.mean())
    batch = max(1, _BATCH // len(differences))
    extreme, done = 0, 0
    while done < n_perm:
        size = min(batch, n_perm - done)
        signs = rng.integers(0, 2, (size, len(differences)), dtype=np.int8) * 2 - 1
        flipped = np.abs(signs @ differences) / len(differences)
        extreme += int((flipped >= observed - 1e-12).sum())
        done += size
    return (1 + extreme) / (1 + n_perm)


def _permutation_p(score, changed, blocks, n_blocks, n_perm, rng):
    """Two-sided p-value for the blocked difference, reshuffling labels within blocks."""
    order = np.argsort(blocks, kind="stable")
    score, changed, blocks = score[order], changed[order], blocks[order]
    ones = np.ones(len(score))
    observed = abs(_blocked_difference(score, changed, blocks, n_blocks, ones))
    extreme = 0
    for _ in range(n_perm):
        # rows are sorted by block, so sorting on (block, random key) shuffles within blocks
        shuffled = changed[np.lexsort((rng.random(len(score)), blocks))]
        drawn = abs(_blocked_difference(score, shuffled, blocks, n_blocks, ones))
        extreme += int(drawn >= observed - 1e-12)
    return (1 + extreme) / (1 + n_perm)


def _two_versions(labels, versions):
    """Return the (baseline, changed) pair, from the argument or from the labels found."""
    found = list(pd.unique(labels.dropna()))
    if versions is None:
        if len(found) != 2:
            raise ValueError(f"expected two versions, found {len(found)}; name two with versions=")
        try:
            return tuple(sorted(found))
        except TypeError:
            return tuple(found)
    versions = tuple(versions)
    if len(versions) != 2 or versions[0] == versions[1]:
        raise ValueError("versions must name two different labels: (baseline, changed)")
    absent = [v for v in versions if v not in found]
    if absent:
        raise ValueError(f"no rows with version {absent[0]!r}")
    return versions


def swap_test(
    data,
    score,
    version,
    *,
    versions=None,
    item=None,
    block=None,
    cluster=None,
    n_perm=5000,
    n_boot=2000,
    level=0.95,
    seed=0,
):
    """Effect of swapping one detail on a judge's scores.

    Args:
        data: Table with one row per scoring: the score a judge gave to one
            item in one version.
        score: Column with the judge's score.
        version: Column saying which version was scored.
        versions: The two version labels as ``(baseline, changed)``. The effect
            is the changed version minus the baseline. By default the two
            labels found in the column, in sorted order.
        item: Column identifying the item, for the paired design in which
            every item was scored in both versions. Items scored in only one
            version are left out, and repeated scorings of an item in one
            version are averaged. Leave it out for the unpaired design.
        block: For the unpaired design, the column within which the versions
            were randomized (the ``block`` given to ``assign``). The effect is
            then computed within blocks, and labels are reshuffled within them.
        cluster: Optional column naming the unit that is resampled together
            for the intervals. In the paired design it should not vary within
            an item.
        n_perm: Number of random exchanges for the p-value.
        n_boot: Number of bootstrap resamples for the intervals.
        level: Coverage of the percentile intervals.
        seed: Seed for the exchanges and the resamples.

    Returns:
        A table with the columns ``quantity``, ``estimate``, ``ci_low``,
        ``ci_high``, ``p_value`` and ``n``. The rows are the mean score in each
        version and the effect. The paired design adds the share of items whose
        score changed at all, and the shares scored higher and lower in the
        changed version. ``n`` counts items; for the unpaired means it counts
        the items scored in that version.

        Only the effect has a p-value. It is two-sided, from sign flips within
        items in the paired design and from reshuffling version labels within
        blocks in the unpaired design. Its smallest possible value is one over
        ``n_perm`` plus one. In the paired design it assumes that, with no
        effect, the two scorings of an item are interchangeable: score both
        versions under the same settings, in random or interleaved order.

        Rows missing the score, the version, or a value in the ``item``,
        ``block`` or ``cluster`` column are left out.
    """
    _inputs.check_columns(data, (score, version, item, block, cluster))
    _inputs.check_resampling(n_boot, level)
    if n_perm < 1:
        raise ValueError("n_perm must be at least 1")
    if item is not None and block is not None:
        raise ValueError("block is for the unpaired design; with item, each item is its own block")
    baseline, changed = _two_versions(data[version], versions)

    scores = _inputs.numeric(data, score)
    keep = ~np.isnan(scores) & data[version].isin([baseline, changed]).to_numpy()
    for column in (item, block, cluster):
        if column is not None:
            keep &= data[column].notna().to_numpy()
    table, scores = data.loc[keep], scores[keep]
    is_changed = (table[version] == changed).to_numpy()
    rng = np.random.default_rng(seed)
    effect = EFFECT.format(changed, baseline)

    if item is not None:
        frame = pd.DataFrame({"item": table[item].to_numpy(), "v": is_changed, "score": scores})
        wide = frame.pivot_table(
            index="item", columns="v", values="score", aggfunc="mean", observed=True
        )
        wide = wide.reindex(columns=[False, True]).dropna()
        if wide.empty:
            raise ValueError("no item was scored in both versions")
        before, after = wide[False].to_numpy(), wide[True].to_numpy()
        differences = after - before
        if cluster is None:
            clusters = np.arange(len(wide))
        else:
            by_item = table.groupby(item, sort=False, observed=True)[cluster].first()
            clusters = by_item.reindex(wide.index)
        _inputs.warn_if_few(np.asarray(clusters))

        columns = np.column_stack(
            [before, after, differences, differences != 0, differences > 0, differences < 0]
        ).astype(float)
        names = [MEAN.format(baseline), MEAN.format(changed), effect]
        names += [CHANGED, HIGHER.format(changed), LOWER.format(changed)]
        estimates = columns.mean(axis=0)
        draws = np.stack(
            [
                np.array([_mean(column, m) for column in columns.T])
                for m in cluster_multipliers(clusters, n_boot, seed)
            ]
        )
        _inputs.warn_if_undefined(estimates, draws)
        p_value = _sign_flip_p(differences, n_perm, rng)
        counts = [len(wide)] * len(names)
    else:
        if not is_changed.any() or is_changed.all():
            raise ValueError("both versions need at least one scored row")
        blocks = np.zeros(len(table), dtype=int)
        if block is not None:
            blocks = pd.factorize(table[block])[0]
        n_blocks = int(blocks.max()) + 1
        clusters = np.arange(len(table)) if cluster is None else table[cluster].to_numpy()
        _inputs.warn_if_few(clusters)

        def compute(w):
            return np.array(
                [
                    _mean(scores, w * ~is_changed),
                    _mean(scores, w * is_changed),
                    _blocked_difference(scores, is_changed, blocks, n_blocks, w),
                ]
            )

        names = [MEAN.format(baseline), MEAN.format(changed), effect]
        estimates = compute(np.ones(len(table)))
        draws = np.stack([compute(m) for m in cluster_multipliers(clusters, n_boot, seed)])
        _inputs.warn_if_undefined(estimates, draws)
        p_value = _permutation_p(scores, is_changed, blocks, n_blocks, n_perm, rng)
        has_1 = np.bincount(blocks, weights=is_changed, minlength=n_blocks) > 0
        has_0 = np.bincount(blocks, weights=~is_changed, minlength=n_blocks) > 0
        compared = int((has_1 & has_0)[blocks].sum())
        counts = [int((~is_changed).sum()), int(is_changed.sum()), compared]

    records = []
    for k, name in enumerate(names):
        low, high = percentile_interval(draws[:, k], level)
        records.append(
            (name, estimates[k], low, high, p_value if name == effect else np.nan, counts[k])
        )
    return pd.DataFrame(
        records, columns=["quantity", "estimate", "ci_low", "ci_high", "p_value", "n"]
    )
