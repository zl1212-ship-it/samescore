"""Tests for equal_score(), on simulated scores (see conftest.py).

In the simulation the human score is quality plus rating noise (standard
deviation 0.6) rounded to half points, and quality has standard deviation 1
within each group. The focal group's average quality is one point lower.
"""

import numpy as np
import pandas as pd
import pytest

import samescore as ss
from samescore.equal_score import (
    AT,
    AT_ESTIMATE,
    EQUAL,
    EQUAL_DOUBLE,
    MINUS,
    RAW,
    RELIABILITY,
    SECOND,
    ZERO,
)

GROUPS = dict(group="group", focal="focal", reference="reference")

# error variance of the simulated human score: rating noise plus rounding to half points
ERROR = 0.6**2 + 0.5**2 / 12
# share of a deviation from the group mean that is quality, not error
WITHIN = 1 / (1 + ERROR)
# what a judge that only tracks quality shows at equal human scores when groups are a point apart
ARTIFACT = -(1 - WITHIN)
# reliability of the human score over both groups together (30% focal, one point apart)
OVERALL = 1 - ERROR / (1 + ERROR + 0.3 * 0.7)
# sample size at which the estimates sit within a few hundredths of these values
LARGE = 30_000


def pick(table, quantity):
    rows = table[table["quantity"] == quantity]
    assert len(rows) == 1
    return rows.iloc[0]


def test_table_layout(simulate_groups):
    data = simulate_groups(n=800)
    table = ss.equal_score(data, "human", "judge", **GROUPS, n_boot=30)
    assert list(table.columns) == [
        "quantity",
        "estimate",
        "ci_low",
        "ci_high",
        "n_focal",
        "n_reference",
        "matched",
    ]
    expected = [RAW, EQUAL] + [AT.format(r) for r in (1.0, 0.9, 0.8, 0.7)] + [ZERO]
    assert list(table["quantity"]) == expected
    with_second = ss.equal_score(data, "human", "judge", **GROUPS, human2="human2", n_boot=30)
    assert list(with_second["quantity"]) == expected[:-1] + [
        EQUAL_DOUBLE,
        SECOND,
        MINUS,
        RELIABILITY,
        AT_ESTIMATE,
        ZERO,
    ]


def test_equal_score_gap_equals_a_groupby_computation(simulate_groups):
    data = simulate_groups(n=3000, judge_bias=-0.2)
    means = data.pivot_table(index="human", columns="group", values="judge", aggfunc="mean")
    counts = data[data["group"] == "focal"].groupby("human").size()
    both = means.dropna()
    by_hand = ((both["focal"] - both["reference"]) * counts[both.index]).sum() / counts[
        both.index
    ].sum()
    row = pick(ss.equal_score(data, "human", "judge", **GROUPS, n_boot=30), EQUAL)
    assert row.estimate == pytest.approx(by_hand)
    assert row.matched == pytest.approx(counts[both.index].sum() / counts.sum())


def test_rating_error_alone_produces_a_gap(simulate_groups):
    # the judge here has no bias at all: it is quality plus its own noise
    table = ss.equal_score(simulate_groups(n=LARGE), "human", "judge", **GROUPS, n_boot=100)
    row = pick(table, EQUAL)
    assert row.estimate == pytest.approx(ARTIFACT, abs=0.03)
    assert row.ci_high < 0
    assert pick(table, RAW).estimate == pytest.approx(0, abs=0.03)


def test_a_second_human_shows_the_same_gap(simulate_groups):
    table = ss.equal_score(
        simulate_groups(n=LARGE), "human", "judge", **GROUPS, human2="human2", n_boot=20
    )
    assert pick(table, SECOND).estimate == pytest.approx(ARTIFACT, abs=0.03)
    assert pick(table, MINUS).estimate == pytest.approx(0, abs=0.04)


def test_the_true_reliability_takes_the_artifact_out(simulate_groups):
    table = ss.equal_score(
        simulate_groups(n=LARGE), "human", "judge", **GROUPS, reliability=[1.0, OVERALL], n_boot=20
    )
    assert pick(table, AT.format(1.0)).estimate == pytest.approx(ARTIFACT, abs=0.03)
    assert pick(table, AT.format(OVERALL)).estimate == pytest.approx(0, abs=0.05)
    assert pick(table, ZERO).estimate == pytest.approx(OVERALL, abs=0.03)


def test_a_planted_bias_is_recovered(simulate_groups):
    data = simulate_groups(n=LARGE, judge_bias=-0.3)
    table = ss.equal_score(
        data, "human", "judge", **GROUPS, human2="human2", reliability=[OVERALL], n_boot=20
    )
    # the plain comparison overstates it: the bias plus the artifact
    assert pick(table, EQUAL).estimate == pytest.approx(-0.3 + ARTIFACT, abs=0.03)
    for quantity in (AT.format(OVERALL), AT_ESTIMATE, MINUS):
        assert pick(table, quantity).estimate == pytest.approx(-0.3, abs=0.05), quantity
    assert pick(table, RELIABILITY).estimate == pytest.approx(OVERALL, abs=0.015)


def test_no_gap_when_the_groups_do_not_differ(simulate_groups):
    data = simulate_groups(n=LARGE, quality_gap=0.0)
    table = ss.equal_score(data, "human", "judge", **GROUPS, human2="human2", n_boot=20)
    for quantity in (RAW, EQUAL, SECOND, MINUS, AT_ESTIMATE):
        assert pick(table, quantity).estimate == pytest.approx(0, abs=0.04), quantity


def test_only_the_corrected_intervals_cover_the_planted_bias(simulate_groups):
    # 100 simulated studies of 1,500 items with a planted bias of -0.3
    covered = {EQUAL: 0, AT_ESTIMATE: 0, MINUS: 0}
    for study in range(100):
        data = simulate_groups(n=1500, seed=study, judge_bias=-0.3)
        table = ss.equal_score(
            data,
            "human",
            "judge",
            **GROUPS,
            human2="human2",
            reliability=None,
            n_boot=150,
            seed=study,
        )
        for quantity in covered:
            row = pick(table, quantity)
            covered[quantity] += row.ci_low <= -0.3 <= row.ci_high
    assert covered[AT_ESTIMATE] / 100 > 0.85
    assert covered[MINUS] / 100 > 0.85
    # the plain comparison measures the bias plus the artifact, so it misses
    assert covered[EQUAL] / 100 < 0.10


def test_degenerate_cases(simulate_groups):
    data = simulate_groups(n=400)
    with pytest.raises(ValueError, match="total weight of zero"):
        ss.equal_score(data.assign(w=0.0), "human", "judge", **GROUPS, weight="w", n_boot=5)
    # with the group as its own stratum, no stratum holds both groups
    apart = ss.equal_score(data, "human", "judge", **GROUPS, strata="group", n_boot=5)
    assert np.isnan(pick(apart, EQUAL).estimate)
    assert pick(apart, EQUAL).matched == 0
    assert np.isnan(pick(apart, AT.format(1.0)).estimate)


def test_second_ratings_on_part_of_the_strata_still_calibrate_the_gap():
    # four prompts that differ in level; only the first prompt was rated twice, so the two
    # human scores agree less there than over all prompts together. Quality has standard
    # deviation 1 within a prompt and the rating error 0.6; the judge takes 0.2 off group B.
    rng = np.random.default_rng(12)
    n = 40_000
    prompt = rng.integers(0, 4, n)
    in_b = rng.random(n) < 0.3
    quality = prompt - 1.0 + rng.normal(0, 1.0, n) - 0.5 * in_b
    human2 = quality + rng.normal(0, 0.6, n)
    data = pd.DataFrame(
        {
            "group": np.where(in_b, "focal", "reference"),
            "prompt": prompt,
            "human": np.round((quality + rng.normal(0, 0.6, n)) * 4) / 4,
            "human2": np.where(prompt == 0, np.round(human2 * 4) / 4, np.nan),
            "judge": quality - 0.2 * in_b + rng.normal(0, 0.3, n),
        }
    )
    table = ss.equal_score(
        data,
        "human",
        "judge",
        **GROUPS,
        strata="prompt",
        human2="human2",
        reliability=None,
        n_boot=20,
    )
    error = 0.6**2 + 0.25**2 / 12
    pooled = 1 - error / data["human"].var(ddof=0)
    assert pick(table, RELIABILITY).estimate == pytest.approx(pooled, abs=0.01)
    assert pick(table, AT_ESTIMATE).estimate == pytest.approx(-0.2, abs=0.03)


def test_a_small_group_gives_a_warning(simulate_groups):
    data = simulate_groups(n=600)
    data["question"] = np.where(data["group"] == "focal", np.arange(600) % 5, 100 + np.arange(600))
    with pytest.warns(UserWarning, match="only 5 independent units .* in the focal group"):
        ss.equal_score(data, "human", "judge", **GROUPS, cluster="question", n_boot=20)


def test_group_labels_with_a_nullable_type_and_missing_values(simulate_groups):
    data = simulate_groups(n=600)
    plain = ss.equal_score(data.iloc[10:], "human", "judge", **GROUPS, n_boot=20)
    data["group"] = data["group"].astype("string")
    data.loc[:9, "group"] = pd.NA
    nullable = ss.equal_score(data, "human", "judge", **GROUPS, n_boot=20)
    assert np.allclose(plain["estimate"], nullable["estimate"], equal_nan=True)


def test_strata_keep_a_prompt_effect_out_of_the_gap():
    # same quality in both groups, no rating error; the judge is half a point harsher on
    # prompt b, where most of the focal group's items are
    rng = np.random.default_rng(4)
    n = 4000
    focal = rng.random(n) < 0.4
    on_b = rng.random(n) < np.where(focal, 0.8, 0.2)
    quality = np.round(rng.normal(0, 1.0, n) * 2) / 2
    data = pd.DataFrame(
        {
            "group": np.where(focal, "focal", "reference"),
            "prompt": np.where(on_b, "b", "a"),
            "human": quality,
            "judge": quality - 0.5 * on_b + rng.normal(0, 0.3, n),
        }
    )
    options = dict(**GROUPS, reliability=[1.0], n_boot=200)
    pooled = ss.equal_score(data, "human", "judge", **options)
    within = ss.equal_score(data, "human", "judge", strata="prompt", **options)
    assert pick(pooled, EQUAL).estimate == pytest.approx(-0.3, abs=0.04)
    assert pick(pooled, EQUAL).ci_high < -0.2
    for quantity in (EQUAL, AT.format(1.0)):
        assert pick(within, quantity).estimate == pytest.approx(0, abs=0.04), quantity


def test_two_strata_columns_work_like_their_combination(simulate_groups):
    data = simulate_groups(n=1500)
    data["a"] = np.arange(len(data)) % 2
    data["b"] = np.arange(len(data)) % 3
    data["ab"] = data["a"].astype(str) + "-" + data["b"].astype(str)
    two = ss.equal_score(data, "human", "judge", **GROUPS, strata=["a", "b"], n_boot=20)
    one = ss.equal_score(data, "human", "judge", **GROUPS, strata="ab", n_boot=20)
    assert np.allclose(two["estimate"], one["estimate"], equal_nan=True)


def test_focal_items_without_a_match_are_left_out():
    data = pd.DataFrame(
        {
            "group": ["focal"] * 3 + ["reference"] * 4,
            "human": [1, 2, 3, 2, 2, 3, 3],
            "judge": [1.0, 2.0, 3.5, 2.5, 3.5, 3.0, 3.0],
        }
    )
    with pytest.warns(UserWarning) as caught:
        table = ss.equal_score(data, "human", "judge", **GROUPS, reliability=None, n_boot=20)
    assert any("independent units" in str(w.message) for w in caught)
    row = pick(table, EQUAL)
    # at 2: 2.0 - 3.0; at 3: 3.5 - 3.0; the focal item scored 1 has nothing to compare with
    assert row.estimate == pytest.approx((-1.0 + 0.5) / 2)
    assert row.matched == pytest.approx(2 / 3)
    assert (row.n_focal, row.n_reference) == (3, 4)
    assert list(table["quantity"]) == [RAW, EQUAL]


def test_double_rated_rows_are_counted_separately(simulate_groups):
    data = simulate_groups(n=1000)
    data.loc[:399, "human2"] = np.nan
    table = ss.equal_score(data, "human", "judge", **GROUPS, human2="human2", n_boot=20)
    rated = data.dropna(subset=["human2"])
    row = pick(table, SECOND)
    assert row.n_focal == (rated["group"] == "focal").sum()
    assert row.n_reference == (rated["group"] == "reference").sum()
    assert pick(table, EQUAL).n_focal == (data["group"] == "focal").sum()
    judge_only = ss.equal_score(rated, "human", "judge", **GROUPS, n_boot=20)
    assert pick(table, EQUAL_DOUBLE).estimate == pytest.approx(pick(judge_only, EQUAL).estimate)


def test_whole_number_weights_equal_repeated_rows(simulate_groups):
    data = simulate_groups(n=800, judge_bias=-0.2)
    data["times"] = np.random.default_rng(2).integers(1, 4, len(data))
    repeated = data.loc[data.index.repeat(data["times"])]
    options = dict(**GROUPS, human2="human2", n_boot=20)
    weighted = ss.equal_score(data, "human", "judge", weight="times", **options)
    plain = ss.equal_score(repeated, "human", "judge", **options)
    assert np.allclose(weighted["estimate"], plain["estimate"], equal_nan=True)


def test_other_groups_and_missing_scores_are_ignored(simulate_groups):
    data = simulate_groups(n=900)
    base = ss.equal_score(data, "human", "judge", **GROUPS, n_boot=20)
    extra = data.copy()
    extra.loc[len(extra)] = {"group": "third", "human": 0.0, "human2": 0.0, "judge": 9.0}
    extra.loc[len(extra)] = {"group": "focal", "human": 0.0, "human2": 0.0, "judge": np.nan}
    again = ss.equal_score(extra, "human", "judge", **GROUPS, n_boot=20)
    assert np.allclose(base["estimate"], again["estimate"], equal_nan=True)


def test_same_seed_same_table(simulate_groups):
    data = simulate_groups(n=600)
    one = ss.equal_score(data, "human", "judge", **GROUPS, n_boot=50, seed=3)
    two = ss.equal_score(data, "human", "judge", **GROUPS, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(one, two)


def test_bad_arguments_are_errors(simulate_groups):
    data = simulate_groups(n=200)
    with pytest.raises(ValueError, match="columns not in data"):
        ss.equal_score(data, "human", "judge", **GROUPS, strata="prompt")
    with pytest.raises(ValueError, match="different groups"):
        ss.equal_score(data, "human", "judge", group="group", focal="focal", reference="focal")
    with pytest.raises(ValueError, match="no rows with group"):
        ss.equal_score(data, "human", "judge", group="group", focal="other", reference="focal")
    with pytest.raises(ValueError, match="reliability"):
        ss.equal_score(data, "human", "judge", **GROUPS, reliability=[1.2])
    with pytest.raises(ValueError, match="both scores"):
        ss.equal_score(
            data.assign(judge=np.where(data["group"] == "focal", np.nan, data["judge"])),
            "human",
            "judge",
            **GROUPS,
        )


def test_categorical_strata_with_unused_categories(simulate_groups):
    data = simulate_groups(n=900)
    data["prompt"] = np.where(np.arange(900) % 3 == 0, "p1", "p2")
    plain = ss.equal_score(data, "human", "judge", **GROUPS, strata="prompt", n_boot=20)
    data["prompt"] = pd.Categorical(data["prompt"], categories=["p0", "p1", "p2", "p3"])
    categorical = ss.equal_score(data, "human", "judge", **GROUPS, strata="prompt", n_boot=20)
    assert np.allclose(plain["estimate"], categorical["estimate"], equal_nan=True)


def test_a_constant_human_score_gives_no_reliability(simulate_groups):
    data = simulate_groups(n=400).assign(human=1.0)
    table = ss.equal_score(data, "human", "judge", **GROUPS, human2="human2", n_boot=20)
    assert np.isnan(pick(table, RELIABILITY).estimate)
    assert np.isnan(pick(table, AT_ESTIMATE).estimate)
