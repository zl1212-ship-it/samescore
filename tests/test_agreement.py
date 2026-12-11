"""Tests for agreement(), on simulated scores (see conftest.py)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import samescore as ss
from samescore import metrics
from samescore.agreement import DIFFERENCE, HUMANS, JUDGE, JUDGE_DOUBLE


def pick(table, comparison, metric, group=None):
    rows = table[(table["comparison"] == comparison) & (table["metric"] == metric)]
    if group is not None:
        rows = rows[rows["group"] == group]
    assert len(rows) == 1
    return rows.iloc[0]


def test_table_layout_without_a_second_human(simulate):
    table = ss.agreement(simulate(), "human", "judge", n_boot=50)
    assert list(table.columns) == ["comparison", "metric", "estimate", "ci_low", "ci_high", "n"]
    assert set(table["comparison"]) == {JUDGE}
    assert list(table["metric"]) == ["exact", "qwk", "pearson", "mean_diff"]


def test_estimates_equal_the_plain_statistics(simulate):
    data = simulate()
    table = ss.agreement(
        data,
        "human",
        "judge",
        human2="human2",
        metrics=["exact", "kappa", "qwk", "rmse"],
        n_boot=50,
    )
    human, human2, judge = data["human"], data["human2"], data["judge"]
    assert pick(table, JUDGE, "exact").estimate == pytest.approx(
        metrics.exact_agreement(human, judge)
    )
    assert pick(table, JUDGE, "kappa").estimate == pytest.approx(metrics.cohen_kappa(human, judge))
    assert pick(table, HUMANS, "qwk").estimate == pytest.approx(
        metrics.quadratic_kappa(human, human2)
    )
    assert pick(table, DIFFERENCE, "rmse").estimate == pytest.approx(
        metrics.rmse(human, judge) - metrics.rmse(human, human2)
    )
    assert (table["n"] == len(data)).all()


def test_intervals_bracket_the_estimates(simulate):
    table = ss.agreement(simulate(), "human", "judge", human2="human2", n_boot=300)
    assert (table["ci_low"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["ci_high"]).all()
    assert (table["ci_low"] < table["ci_high"]).all()


def test_same_seed_same_table(simulate):
    data = simulate()
    one = ss.agreement(data, "human", "judge", n_boot=100, seed=4)
    two = ss.agreement(data, "human", "judge", n_boot=100, seed=4)
    other = ss.agreement(data, "human", "judge", n_boot=100, seed=5)
    pd.testing.assert_frame_equal(one, two)
    assert not one["ci_low"].equals(other["ci_low"])


def test_a_judge_as_good_as_a_person_is_not_told_apart(simulate):
    data = simulate(n=1500, human_noise=0.7, judge_noise=0.7)
    gap = pick(ss.agreement(data, "human", "judge", human2="human2", n_boot=400), DIFFERENCE, "qwk")
    assert gap.ci_low < 0 < gap.ci_high


def test_a_noisier_judge_falls_below_the_human_benchmark(simulate):
    data = simulate(n=1500, human_noise=0.5, judge_noise=1.2)
    table = ss.agreement(data, "human", "judge", human2="human2", n_boot=400)
    for metric in ("exact", "qwk", "pearson"):
        assert pick(table, DIFFERENCE, metric).ci_high < 0


def test_a_lenient_judge_shows_in_the_mean_difference(simulate):
    data = simulate(n=1500, judge_shift=0.5)
    row = pick(ss.agreement(data, "human", "judge", n_boot=300), JUDGE, "mean_diff")
    assert row.ci_low > 0.3
    assert row.ci_high < 0.7


def test_rows_with_missing_scores_are_left_out(simulate):
    data = simulate(n=300)
    data.loc[:9, "judge"] = np.nan
    data.loc[50:149, "human2"] = np.nan
    table = ss.agreement(data, "human", "judge", human2="human2", n_boot=50)
    assert pick(table, JUDGE, "exact").n == 290
    assert pick(table, JUDGE_DOUBLE, "exact").n == 190
    assert pick(table, HUMANS, "exact").n == 190
    kept = data.dropna()
    assert pick(table, HUMANS, "exact").estimate == pytest.approx(
        metrics.exact_agreement(kept["human"], kept["human2"])
    )


def test_by_reports_each_group_separately(simulate):
    data = simulate(n=800)
    data["group"] = np.where(data["item"] % 4 == 0, "b", "a")
    table = ss.agreement(data, "human", "judge", by="group", n_boot=50)
    assert list(table.columns)[0] == "group"
    assert list(table["group"].unique()) == ["a", "b"]
    for group, rows in data.groupby("group"):
        assert pick(table, JUDGE, "qwk", group=group).estimate == pytest.approx(
            metrics.quadratic_kappa(rows["human"], rows["judge"])
        )
        assert pick(table, JUDGE, "qwk", group=group).n == len(rows)


def test_by_keeps_groups_with_labels_of_different_types(simulate):
    data = simulate(n=400)
    data["group"] = ["even" if item % 2 == 0 else 1 for item in data["item"]]
    table = ss.agreement(data, "human", "judge", by="group", n_boot=20)
    assert set(table["group"]) == {"even", 1}


def test_clustering_widens_the_interval_when_errors_are_shared(simulate):
    # the judge's error has a part shared by all items of a question
    data = simulate(n=2000, n_questions=25)
    by_row = pick(ss.agreement(data, "human", "judge", n_boot=400), JUDGE, "mean_diff")
    by_question = pick(
        ss.agreement(data, "human", "judge", cluster="question", n_boot=400), JUDGE, "mean_diff"
    )
    assert by_question.estimate == pytest.approx(by_row.estimate)
    assert (by_question.ci_high - by_question.ci_low) > 2 * (by_row.ci_high - by_row.ci_low)


def test_whole_number_weights_equal_repeated_rows(simulate):
    data = simulate(n=300)
    data["times"] = np.random.default_rng(9).integers(1, 4, len(data))
    repeated = data.loc[data.index.repeat(data["times"])]
    weighted = ss.agreement(data, "human", "judge", weight="times", n_boot=20)
    plain = ss.agreement(repeated, "human", "judge", n_boot=20)
    assert np.allclose(weighted["estimate"], plain["estimate"])


def test_interval_covers_the_true_agreement_most_of_the_time():
    # two raters who agree on each item with probability 0.7, 150 simulated studies
    rng = np.random.default_rng(21)
    covered = 0
    for study in range(150):
        human = rng.integers(1, 5, 200)
        judge = np.where(rng.random(200) < 0.7, human, human + 1)
        data = pd.DataFrame({"human": human, "judge": judge})
        row = pick(
            ss.agreement(data, "human", "judge", metrics="exact", n_boot=200, seed=study),
            JUDGE,
            "exact",
        )
        covered += row.ci_low <= 0.7 <= row.ci_high
    assert covered / 150 > 0.88


def test_only_the_clustered_interval_holds_up_when_errors_are_shared():
    # 200 simulated studies of 30 questions with 20 items each. The judge's error has a part
    # shared by every item of a question, and its true mean is zero.
    rng = np.random.default_rng(33)
    question = np.repeat(np.arange(30), 20)
    by_question = by_row = 0
    for study in range(200):
        human = rng.normal(3.5, 1.0, 600)
        judge = human + rng.normal(0, 0.4, 30)[question] + rng.normal(0, 0.5, 600)
        data = pd.DataFrame({"question": question, "human": human, "judge": judge})
        options = dict(metrics="mean_diff", n_boot=200, seed=study)
        clustered = ss.agreement(data, "human", "judge", cluster="question", **options).iloc[0]
        plain = ss.agreement(data, "human", "judge", **options).iloc[0]
        by_question += clustered.ci_low <= 0 <= clustered.ci_high
        by_row += plain.ci_low <= 0 <= plain.ci_high
    assert by_question / 200 > 0.88
    assert by_row / 200 < 0.60


def test_few_units_give_a_warning(simulate):
    with pytest.warns(UserWarning, match="independent units"):
        ss.agreement(simulate(n=12), "human", "judge", n_boot=20)
    with pytest.warns(UserWarning, match="independent units"):
        ss.agreement(
            simulate(n=400, n_questions=8), "human", "judge", cluster="question", n_boot=20
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ss.agreement(simulate(n=400), "human", "judge", n_boot=20)


def test_a_small_group_gives_a_warning(simulate):
    data = simulate(n=400)
    data["group"] = np.where(data["item"] < 10, "few", "many")
    with pytest.warns(UserWarning, match="only 10 independent units .* in group 'few'"):
        ss.agreement(data, "human", "judge", by="group", n_boot=20)


def test_few_double_rated_rows_give_a_warning(simulate):
    data = simulate(n=400)
    data.loc[8:, "human2"] = np.nan
    with pytest.warns(UserWarning, match="only 8 independent units .* double-rated rows"):
        ss.agreement(data, "human", "judge", human2="human2", n_boot=20)


def test_rows_missing_a_cluster_or_weight_are_left_out(simulate):
    data = simulate(n=300)
    data["question"] = np.arange(len(data)) % 30
    data["w"] = 1.0
    data.loc[:9, "question"] = np.nan
    data.loc[10:19, "w"] = np.nan
    table = ss.agreement(
        data, "human", "judge", cluster="question", weight="w", metrics="exact", n_boot=20
    )
    kept = data.iloc[20:]
    assert pick(table, JUDGE, "exact").n == 280
    assert pick(table, JUDGE, "exact").estimate == pytest.approx(
        metrics.exact_agreement(kept["human"], kept["judge"])
    )


def test_group_labels_with_a_nullable_type_and_missing_values(simulate):
    data = simulate(n=400)
    data["group"] = pd.array(np.where(data["item"] % 2 == 0, "a", "b"), dtype="string")
    data.loc[:9, "group"] = pd.NA
    table = ss.agreement(data, "human", "judge", by="group", metrics="exact", n_boot=20)
    assert list(table["group"]) == ["a", "b"]
    assert table["n"].sum() == 390


def test_bad_arguments_are_errors(simulate):
    data = simulate(n=100)
    with pytest.raises(ValueError, match="columns not in data"):
        ss.agreement(data, "human", "machine")
    with pytest.raises(ValueError, match="unknown metrics"):
        ss.agreement(data, "human", "judge", metrics=["exact", "accuracy"])
    with pytest.raises(ValueError, match="level"):
        ss.agreement(data, "human", "judge", level=95)
    with pytest.raises(ValueError, match="n_boot"):
        ss.agreement(data, "human", "judge", n_boot=0)
    with pytest.raises(ValueError, match="must hold numbers"):
        ss.agreement(data.assign(judge="high"), "human", "judge")
    with pytest.raises(ValueError, match="non-negative"):
        ss.agreement(data.assign(w=-1.0), "human", "judge", weight="w")
    with pytest.raises(ValueError, match="no rows"):
        ss.agreement(data.assign(q=np.nan), "human", "judge", cluster="q")
    with pytest.raises(ValueError, match="no rows"):
        ss.agreement(data.assign(judge=np.nan), "human", "judge")
    with pytest.raises(ValueError, match="infinite"):
        ss.agreement(data.assign(judge=np.inf), "human", "judge")
    with pytest.raises(ValueError, match="total weight of zero"):
        ss.agreement(data.assign(w=0.0), "human", "judge", weight="w")
    with pytest.raises(ValueError, match="no group labels"):
        ss.agreement(data.assign(g=np.nan), "human", "judge", by="g")


def test_groups_without_usable_rows_are_skipped(simulate):
    data = simulate(n=400)
    data["group"] = np.where(data["item"] % 2 == 0, "a", "b")
    data.loc[data["group"] == "b", "human2"] = np.nan
    data.loc[:3, "group"] = "c"
    data.loc[:3, "judge"] = np.nan
    with pytest.warns(UserWarning, match=r"groups left out, .*\['c'\]"):
        table = ss.agreement(
            data, "human", "judge", human2="human2", by="group", metrics="exact", n_boot=20
        )
    assert set(table["group"]) == {"a", "b"}
    assert set(table.loc[table["group"] == "b", "comparison"]) == {JUDGE}
    # the only rows with a judge score have no group label
    unlabelled = data.assign(judge=np.where(data["item"] < 5, 1.0, np.nan)).astype(
        {"group": object}
    )
    unlabelled.loc[:4, "group"] = None
    with pytest.raises(ValueError, match="no rows with a label"):
        ss.agreement(unlabelled, "human", "judge", by="group", n_boot=20)
