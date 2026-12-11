"""Turn several human ratings per item into pairs of ratings.

``agreement``, ``equal_score`` and ``decisions`` take one human score per row
and, for their comparisons with a second human, a second score in another
column. Data in which an item was rated by a varying number of people comes as
one row per rating instead. ``pair_ratings`` bridges the two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from samescore import _inputs

__all__ = ["pair_ratings"]

# names the output uses; a kept column may not take one of them
_TAKEN = ("item", "human", "human2", "weight", "_rater", "_rater2", "_rating")


def pair_ratings(data, item, rater, score, *, keep=None):
    """Pair up the ratings that different raters gave to the same item.

    Every ordered pair of ratings counts: with raters X and Y on an item there
    is one row with X's score as ``human`` and Y's as ``human2``, and one the
    other way around. Items rated by only one rater are left out, and a rater
    who rated an item twice is not paired with themself.

    Because single-rated items are left out, a judge's agreement with human
    scores computed on the pairs covers only the items with two or more
    raters. For agreement on every rating, pass the original table of ratings
    to ``agreement`` as well.

    Args:
        data: Table with one row per rating.
        item: Column identifying the item that was rated.
        rater: Column identifying the rater.
        score: Column with the rating.
        keep: Optional column, or list of columns, to carry over from the row
            of the first rating: a judge's score for the item, its group or
            its question. The item column is always included, as ``item``.

    Returns:
        A table with the columns ``item``, ``human``, ``human2`` and
        ``weight``, followed by the ``keep`` columns. ``weight`` is one over
        the number of ratings the first one is paired with, so every rating of
        an item with two or more raters counts once in total; pass it as
        ``weight`` to the other functions. Rows that share an item are not
        independent: resample by item, or by something larger, through
        ``cluster``.
    """
    keep = [column for column in _inputs.column_list(keep) if column != item]
    _inputs.check_columns(data, (item, rater, score, *keep))
    taken = [column for column in keep if column in _TAKEN]
    if taken:
        raise ValueError(f"keep cannot include columns named {taken}: the output uses those names")

    ratings = pd.DataFrame(
        {
            "item": data[item].reset_index(drop=True),
            "_rater": data[rater].reset_index(drop=True),
            "human": data[score].reset_index(drop=True),
        }
    )
    for column in keep:
        ratings[column] = data[column].reset_index(drop=True)
    ratings = ratings[data[[item, rater, score]].notna().all(axis=1).to_numpy()]
    ratings = ratings.reset_index(drop=True)
    ratings["_rating"] = np.arange(len(ratings))
    second = ratings[["item", "_rater", "human"]].rename(
        columns={"_rater": "_rater2", "human": "human2"}
    )
    pairs = ratings.merge(second, on="item")
    pairs = pairs[pairs["_rater"] != pairs["_rater2"]]
    pairs["weight"] = 1 / pairs.groupby("_rating")["_rating"].transform("size")
    return pairs[["item", "human", "human2", "weight", *keep]].reset_index(drop=True)
