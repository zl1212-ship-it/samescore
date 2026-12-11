"""Tests for pair_ratings(), on a small made-up table."""

import pandas as pd
import pytest

import samescore as ss


@pytest.fixture
def ratings():
    return pd.DataFrame(
        {
            "essay": ["e1", "e1", "e1", "e2", "e2", "e3", "e4", "e4"],
            "rater": ["x", "y", "z", "x", "y", "x", "y", "y"],
            "score": [4, 5, 3, 2, 2, 6, 1, 3],
            "prompt": ["p", "p", "p", "q", "q", "q", "p", "p"],
            "judge": [4.2, 4.2, 4.2, 2.5, 2.5, 5.0, 1.5, 1.5],
        }
    )


def test_every_ordered_pair_of_different_raters(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score")
    assert list(pairs.columns) == ["item", "human", "human2", "weight"]
    # e1 has three raters (six ordered pairs), e2 has two (two pairs)
    assert pairs["item"].value_counts().to_dict() == {"e1": 6, "e2": 2}
    e2 = pairs[pairs["item"] == "e2"]
    assert sorted(zip(e2["human"], e2["human2"])) == [(2, 2), (2, 2)]
    e1 = pairs[pairs["item"] == "e1"]
    assert sorted(zip(e1["human"], e1["human2"])) == [
        (3, 4),
        (3, 5),
        (4, 3),
        (4, 5),
        (5, 3),
        (5, 4),
    ]


def test_items_with_one_rater_are_left_out(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score")
    # e3 has one rating; e4 has two ratings by the same rater
    assert set(pairs["item"]) == {"e1", "e2"}


def test_each_rating_has_a_total_weight_of_one(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score")
    assert pairs[pairs["item"] == "e1"]["weight"].tolist() == [0.5] * 6
    assert pairs[pairs["item"] == "e2"]["weight"].tolist() == [1.0] * 2
    assert pairs["weight"].sum() == pytest.approx(5)


def test_keep_carries_columns_from_the_first_rating(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score", keep=["judge", "prompt"])
    assert list(pairs.columns) == ["item", "human", "human2", "weight", "judge", "prompt"]
    assert pairs.groupby("item")["judge"].first().to_dict() == {"e1": 4.2, "e2": 2.5}
    one = ss.pair_ratings(ratings, "essay", "rater", "score", keep="prompt")
    assert list(one.columns) == ["item", "human", "human2", "weight", "prompt"]


def test_pairs_feed_the_other_functions(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score", keep="judge")
    with pytest.warns(UserWarning, match="independent units"):
        table = ss.agreement(
            pairs,
            "human",
            "judge",
            human2="human2",
            weight="weight",
            cluster="item",
            metrics="mean_diff",
            n_boot=20,
        )
    # with the weights every rating counts once: scores 4, 5, 3, 2, 2 against 4.2 and 2.5
    judge_row = table[table["comparison"] == "judge vs human"].iloc[0]
    assert judge_row.estimate == pytest.approx((4.2 * 3 + 2.5 * 2 - (4 + 5 + 3 + 2 + 2)) / 5)


def test_missing_values_and_bad_columns(ratings):
    with_gap = ratings.copy()
    with_gap.loc[0, "score"] = None
    pairs = ss.pair_ratings(with_gap, "essay", "rater", "score")
    assert pairs["item"].value_counts().to_dict() == {"e1": 2, "e2": 2}
    with pytest.raises(ValueError, match="columns not in data"):
        ss.pair_ratings(ratings, "essay", "grader", "score")


def test_keep_may_name_the_rater_and_item_columns(ratings):
    pairs = ss.pair_ratings(ratings, "essay", "rater", "score", keep=["rater", "essay", "judge"])
    assert list(pairs.columns) == ["item", "human", "human2", "weight", "rater", "judge"]
    first_rater = pairs.groupby("item")["rater"].agg(lambda r: sorted(set(r)))
    assert first_rater.to_dict() == {"e1": ["x", "y", "z"], "e2": ["x", "y"]}


def test_keep_cannot_take_a_name_the_output_uses(ratings):
    with pytest.raises(ValueError, match="output uses those names"):
        ss.pair_ratings(ratings.assign(weight=1.0), "essay", "rater", "score", keep="weight")
