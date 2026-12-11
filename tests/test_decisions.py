"""Tests for decisions(), on small made-up tables and simulated scores (see conftest.py)."""

import numpy as np
import pandas as pd
import pytest

import samescore as ss
from samescore.decisions import (
    DOUBLE,
    EQUAL,
    FAIL,
    HUMAN_PASS,
    JUDGE_PASS,
    MINUS,
    MIX,
    PASS,
    SECOND_FAIL,
    SECOND_PASS,
    UNMATCHED,
)

GROUPS = dict(group="group", focal="focal", reference="reference")
LARGE = 30_000


def pick(table, quantity):
    rows = table[table["quantity"] == quantity]
    assert len(rows) == 1
    return rows.iloc[0]


@pytest.fixture
def small():
    """Eight focal and eight reference items on a 1 to 4 scale; a 3 or more passes."""
    return pd.DataFrame(
        {
            "group": ["focal"] * 8 + ["reference"] * 8,
            "human": [3, 3, 3, 4, 2, 2, 1, 1, 3, 4, 4, 4, 2, 2, 2, 1],
            "judge": [2, 2, 3, 4, 3, 2, 1, 1, 2, 4, 4, 3, 3, 3, 2, 1],
        }
    )


def test_table_layout(simulate_groups):
    data = simulate_groups(n=800)
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, n_boot=20)
    assert list(table.columns) == [
        "quantity",
        "focal",
        "reference",
        "difference",
        "ci_low",
        "ci_high",
        "n_focal",
        "n_reference",
    ]
    plain = [HUMAN_PASS, JUDGE_PASS]
    plain += [FAIL, MIX.format(FAIL), EQUAL.format(FAIL), UNMATCHED.format(FAIL)]
    plain += [PASS, MIX.format(PASS), EQUAL.format(PASS), UNMATCHED.format(PASS)]
    assert list(table["quantity"]) == plain
    with_second = ss.decisions(
        data, "human", "judge", **GROUPS, cutoff=0, human2="human2", n_boot=20
    )
    assert list(with_second["quantity"]) == [
        HUMAN_PASS,
        JUDGE_PASS,
        FAIL,
        MIX.format(FAIL),
        EQUAL.format(FAIL),
        UNMATCHED.format(FAIL),
        DOUBLE.format(FAIL),
        SECOND_FAIL,
        MINUS.format(FAIL),
        PASS,
        MIX.format(PASS),
        EQUAL.format(PASS),
        UNMATCHED.format(PASS),
        DOUBLE.format(PASS),
        SECOND_PASS,
        MINUS.format(PASS),
    ]


def test_rates_by_hand(small):
    with pytest.warns(UserWarning):
        table = ss.decisions(small, "human", "judge", **GROUPS, cutoff=3, n_boot=20)
    row = pick(table, HUMAN_PASS)
    assert (row.focal, row.reference, row.difference) == (0.5, 0.5, 0.0)
    row = pick(table, JUDGE_PASS)
    assert (row.focal, row.reference) == (3 / 8, 5 / 8)
    # human passes, focal: 3, 3, 3, 4 with judge 2, 2, 3, 4; reference: 3, 4, 4, 4 with 2, 4, 4, 3
    row = pick(table, FAIL)
    assert (row.focal, row.reference, row.difference) == (0.5, 0.25, 0.25)
    assert (row.n_focal, row.n_reference) == (4, 4)
    # human fails, focal: 2, 2, 1, 1 with judge 3, 2, 1, 1; reference: 2, 2, 2, 1 with 3, 3, 2, 1
    row = pick(table, PASS)
    assert (row.focal, row.reference, row.difference) == (0.25, 0.5, -0.25)


def test_split_by_hand(small):
    with pytest.warns(UserWarning):
        table = ss.decisions(small, "human", "judge", **GROUPS, cutoff=3, n_boot=20)
    # Among human passes the reference group is failed at 3 (1 of 1) and never at 4 (0 of 3).
    # With the focal mix (three 3s, one 4) that rate would be 0.75; the focal rate is 0.5.
    assert pick(table, MIX.format(FAIL)).difference == pytest.approx(0.75 - 0.25)
    assert pick(table, EQUAL.format(FAIL)).difference == pytest.approx(0.5 - 0.75)
    # Among human fails the reference group is passed at 2 (2 of 3) and never at 1 (0 of 1).
    # With the focal mix (two 2s, two 1s) that rate would be 1/3; the focal rate is 0.25.
    assert pick(table, MIX.format(PASS)).difference == pytest.approx(1 / 3 - 0.5)
    assert pick(table, EQUAL.format(PASS)).difference == pytest.approx(0.25 - 1 / 3)


def test_the_parts_add_up_to_the_difference(simulate_groups):
    data = simulate_groups(n=3000, judge_bias=-0.2)
    data["prompt"] = np.arange(len(data)) % 7
    for strata in (None, "prompt"):
        table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, strata=strata, n_boot=20)
        for name in (FAIL, PASS):
            parts = sum(
                pick(table, label.format(name)).difference for label in (MIX, EQUAL, UNMATCHED)
            )
            assert parts == pytest.approx(pick(table, name).difference)


def test_focal_items_with_no_match_are_kept_out_of_the_equal_score_part():
    # In stratum s1 both groups are failed at the same rate (20%); stratum s2 holds focal
    # items only, failed at 60%. The whole gap comes from s2, none of it at equal scores.
    rows = []
    for stratum, group, n, failed in (("s1", "focal", 100, 20), ("s1", "reference", 100, 20),
                                      ("s2", "focal", 100, 60)):  # fmt: skip
        judge = np.r_[np.full(failed, 3.0), np.full(n - failed, 5.0)]
        rows.append(pd.DataFrame({"s": stratum, "group": group, "human": 5.0, "judge": judge}))
    data = pd.concat(rows, ignore_index=True)
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=4, strata="s", n_boot=50)
    assert pick(table, FAIL).difference == pytest.approx(0.4 - 0.2)
    assert pick(table, MIX.format(FAIL)).difference == pytest.approx(0.0)
    assert pick(table, EQUAL.format(FAIL)).difference == pytest.approx(0.0)
    assert pick(table, UNMATCHED.format(FAIL)).difference == pytest.approx(0.2)


def test_a_small_group_gives_a_warning(simulate_groups):
    data = simulate_groups(n=600)
    data["question"] = np.where(data["group"] == "focal", np.arange(600) % 5, 100 + np.arange(600))
    with pytest.warns(UserWarning, match="only 5 independent units .* in the focal group"):
        ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, cluster="question", n_boot=20)


def test_a_gap_that_is_only_score_mix_is_put_in_the_mix_part():
    # no rating error and no group-specific judging: the judge is the human score plus noise;
    # the focal group's scores are lower, so its passes sit closer to the cutoff
    rng = np.random.default_rng(6)
    focal = rng.random(LARGE) < 0.3
    human = np.clip(np.rint(rng.normal(3.5, 1.0, LARGE) - 0.8 * focal), 1, 6)
    data = pd.DataFrame(
        {
            "group": np.where(focal, "focal", "reference"),
            "human": human,
            "judge": human + rng.normal(0, 0.7, LARGE),
        }
    )
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=4, judge_cutoff=3.5, n_boot=20)
    assert pick(table, FAIL).difference > 0.03
    assert pick(table, MIX.format(FAIL)).difference == pytest.approx(
        pick(table, FAIL).difference, abs=0.01
    )
    assert pick(table, EQUAL.format(FAIL)).difference == pytest.approx(0, abs=0.01)
    assert pick(table, EQUAL.format(PASS)).difference == pytest.approx(0, abs=0.01)


def test_a_planted_bias_shows_at_equal_human_scores():
    rng = np.random.default_rng(7)
    focal = rng.random(LARGE) < 0.3
    human = np.clip(np.rint(rng.normal(3.5, 1.0, LARGE)), 1, 6)
    data = pd.DataFrame(
        {
            "group": np.where(focal, "focal", "reference"),
            "human": human,
            "judge": human - 0.5 * focal + rng.normal(0, 0.7, LARGE),
        }
    )
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=4, judge_cutoff=3.5, n_boot=100)
    fails = pick(table, EQUAL.format(FAIL))
    assert fails.difference > 0.05
    assert fails.ci_low > 0
    passes = pick(table, EQUAL.format(PASS))
    assert passes.difference < -0.03
    assert passes.ci_high < 0
    # the groups have the same human scores here, so nothing comes from the mix
    assert pick(table, MIX.format(FAIL)).difference == pytest.approx(0, abs=0.01)


def test_a_second_human_shows_what_rating_error_does(simulate_groups):
    # the judge is as noisy as a human rater and has no bias; human scores are rounded to half
    # points, so a judge score of -0.25 or more corresponds to a rounded score of 0 or more
    data = simulate_groups(n=LARGE, judge_noise=0.6)
    table = ss.decisions(
        data, "human", "judge", **GROUPS, cutoff=0, judge_cutoff=-0.25, human2="human2", n_boot=20
    )
    # at equal human scores the focal group is still failed more often: the rating-error artifact
    assert pick(table, EQUAL.format(FAIL)).difference > 0.02
    # a second human rater shows the same thing, so nothing is left for the judge
    assert pick(table, SECOND_FAIL).difference == pytest.approx(
        pick(table, DOUBLE.format(FAIL)).difference, abs=0.02
    )
    assert pick(table, MINUS.format(FAIL)).difference == pytest.approx(0, abs=0.02)
    assert pick(table, MINUS.format(PASS)).difference == pytest.approx(0, abs=0.02)


def test_judge_cutoff_defaults_to_the_cutoff(simulate_groups):
    data = simulate_groups(n=1000)
    default = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, n_boot=20)
    same = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, judge_cutoff=0, n_boot=20)
    lower = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, judge_cutoff=-0.5, n_boot=20)
    pd.testing.assert_frame_equal(default, same)
    assert pick(lower, JUDGE_PASS).focal > pick(default, JUDGE_PASS).focal
    assert pick(lower, HUMAN_PASS).focal == pick(default, HUMAN_PASS).focal


def test_strata_change_only_the_split(simulate_groups):
    data = simulate_groups(n=3000, judge_bias=-0.2)
    data["prompt"] = np.arange(len(data)) % 4
    pooled = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, n_boot=20)
    within = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, strata="prompt", n_boot=20)
    for name in (HUMAN_PASS, JUDGE_PASS, FAIL, PASS):
        assert pick(pooled, name).difference == pytest.approx(pick(within, name).difference)
    assert (
        pick(pooled, EQUAL.format(FAIL)).difference != pick(within, EQUAL.format(FAIL)).difference
    )
    parts = pick(within, MIX.format(FAIL)).difference + pick(within, EQUAL.format(FAIL)).difference
    assert parts == pytest.approx(pick(within, FAIL).difference)


def test_double_rated_rows_are_counted_separately(simulate_groups):
    data = simulate_groups(n=1200)
    data.loc[:499, "human2"] = np.nan
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, human2="human2", n_boot=20)
    rated = data.dropna(subset=["human2"])
    passed = rated[rated["human"] >= 0]
    row = pick(table, SECOND_FAIL)
    assert row.n_focal == (passed["group"] == "focal").sum()
    assert row.n_reference == (passed["group"] == "reference").sum()
    by_hand = passed.assign(fail=passed["human2"] < 0).groupby("group")["fail"].mean()
    assert row.focal == pytest.approx(by_hand["focal"])
    assert row.reference == pytest.approx(by_hand["reference"])
    judge_only = ss.decisions(rated, "human", "judge", **GROUPS, cutoff=0, n_boot=20)
    assert pick(table, DOUBLE.format(FAIL)).difference == pytest.approx(
        pick(judge_only, FAIL).difference
    )
    assert pick(table, FAIL).n_focal > row.n_focal


def test_intervals_bracket_the_differences(simulate_groups):
    table = ss.decisions(
        simulate_groups(n=2000, judge_bias=-0.2),
        "human",
        "judge",
        **GROUPS,
        cutoff=0,
        human2="human2",
        n_boot=200,
    )
    assert (table["ci_low"] <= table["difference"]).all()
    assert (table["difference"] <= table["ci_high"]).all()


def test_whole_number_weights_equal_repeated_rows(simulate_groups):
    data = simulate_groups(n=800, judge_bias=-0.2)
    data["times"] = np.random.default_rng(2).integers(1, 4, len(data))
    repeated = data.loc[data.index.repeat(data["times"])]
    options = dict(**GROUPS, cutoff=0, human2="human2", n_boot=20)
    weighted = ss.decisions(data, "human", "judge", weight="times", **options)
    plain = ss.decisions(repeated, "human", "judge", **options)
    for column in ("focal", "reference", "difference"):
        assert np.allclose(weighted[column], plain[column], equal_nan=True)


def test_same_seed_same_table(simulate_groups):
    data = simulate_groups(n=600)
    one = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, n_boot=50, seed=3)
    two = ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(one, two)


def test_degenerate_cases_give_not_a_number(simulate_groups):
    data = simulate_groups(n=400)
    # nobody passes: no rate among human passes, and nothing to split
    table = ss.decisions(data, "human", "judge", **GROUPS, cutoff=99, n_boot=5)
    assert np.isnan(pick(table, FAIL).difference)
    assert np.isnan(pick(table, MIX.format(FAIL)).difference)
    assert pick(table, HUMAN_PASS).focal == 0


def test_bad_arguments_are_errors(simulate_groups):
    data = simulate_groups(n=200)
    with pytest.raises(ValueError, match="columns not in data"):
        ss.decisions(data, "human", "judge", **GROUPS, cutoff=0, strata="prompt")
    with pytest.raises(ValueError, match="different groups"):
        ss.decisions(
            data, "human", "judge", group="group", focal="focal", reference="focal", cutoff=0
        )
    with pytest.raises(ValueError, match="both scores"):
        ss.decisions(
            data.assign(judge=np.where(data["group"] == "focal", np.nan, data["judge"])),
            "human",
            "judge",
            **GROUPS,
            cutoff=0,
        )
    with pytest.raises(TypeError):
        ss.decisions(data, "human", "judge", **GROUPS)
