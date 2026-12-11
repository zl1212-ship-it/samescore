"""Tests for assign() and swap_test(), on simulated scores."""

import numpy as np
import pandas as pd
import pytest

import samescore as ss
from samescore.swap import CHANGED, EFFECT, HIGHER, LOWER, MEAN


def pick(table, quantity):
    rows = table[table["quantity"] == quantity]
    assert len(rows) == 1
    return rows.iloc[0]


def paired(n=400, effect=0.0, seed=0, noise=0.3):
    """Every item scored twice: as ``original`` and, with ``effect`` added, as ``swapped``."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(3.5, 1.0, n)
    rows = []
    for version, shift in (("original", 0.0), ("swapped", effect)):
        rows.append(
            pd.DataFrame(
                {
                    "item": np.arange(n),
                    "question": np.arange(n) % 40,
                    "version": version,
                    "score": quality + shift + rng.normal(0, noise, n),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def unpaired(n=600, effect=0.0, seed=0, n_blocks=6):
    """Each item scored once, in the version that assign() drew within its block."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"item": np.arange(n), "block": np.arange(n) % n_blocks})
    table["version"] = ss.assign(table, ("original", "swapped"), block="block", seed=seed)
    level = table["block"] * 0.5
    table["score"] = level + effect * (table["version"] == "swapped") + rng.normal(0, 1.0, n)
    return table


# ---------------------------------------------------------------- assign


def test_assign_balances_versions_within_blocks():
    table = pd.DataFrame({"block": np.repeat(["x", "y", "z"], [10, 7, 4])})
    version = ss.assign(table, block="block", seed=1)
    assert version.name == "version"
    assert version.index.equals(table.index)
    counts = pd.crosstab(table["block"], version)
    assert (counts.loc["x"] == 5).all()
    assert (counts.loc["z"] == 2).all()
    assert sorted(counts.loc["y"]) == [3, 4]


def test_assign_is_reproducible_and_depends_on_the_seed():
    table = pd.DataFrame({"block": np.arange(200) % 5})
    one = ss.assign(table, block="block", seed=3)
    assert one.equals(ss.assign(table, block="block", seed=3))
    assert not one.equals(ss.assign(table, block="block", seed=4))


def test_assign_gives_the_leftover_row_to_either_version():
    # 300 blocks of three rows: the version that gets two rows should vary
    table = pd.DataFrame({"block": np.repeat(np.arange(300), 3)})
    version = ss.assign(table, block="block", seed=0)
    twice_a = (pd.crosstab(table["block"], version)["a"] == 2).mean()
    assert 0.4 < twice_a < 0.6


def test_assign_handles_more_than_two_versions_and_keeps_the_index():
    table = pd.DataFrame({"x": range(9)}, index=list("abcdefghi"))
    version = ss.assign(table, versions=("one", "two", "three"), seed=2)
    assert list(version.index) == list("abcdefghi")
    assert version.value_counts().to_dict() == {"one": 3, "two": 3, "three": 3}


def test_assign_rejects_bad_input():
    table = pd.DataFrame({"block": ["x", None, "y"]})
    with pytest.raises(ValueError, match="different labels"):
        ss.assign(table, versions=("a", "a"))
    with pytest.raises(ValueError, match="missing values"):
        ss.assign(table, block="block")
    with pytest.raises(ValueError, match="columns not in data"):
        ss.assign(table, block="nothing")


# ---------------------------------------------------------------- paired design


def test_paired_table_layout():
    table = ss.swap_test(paired(), "score", "version", item="item", n_perm=50, n_boot=20)
    assert list(table.columns) == ["quantity", "estimate", "ci_low", "ci_high", "p_value", "n"]
    assert list(table["quantity"]) == [
        MEAN.format("original"),
        MEAN.format("swapped"),
        EFFECT.format("swapped", "original"),
        CHANGED,
        HIGHER.format("swapped"),
        LOWER.format("swapped"),
    ]
    assert table["p_value"].notna().sum() == 1
    assert (table["n"] == 400).all()


def test_paired_estimates_by_hand():
    data = pd.DataFrame(
        {
            "item": [1, 2, 3, 4] * 2,
            "version": ["a"] * 4 + ["b"] * 4,
            "score": [1, 2, 3, 4, 1, 3, 5, 3],
        }
    )
    with pytest.warns(UserWarning, match="independent units"):
        table = ss.swap_test(data, "score", "version", item="item", n_perm=50, n_boot=20)
    # differences b minus a: 0, +1, +2, -1
    assert pick(table, EFFECT.format("b", "a")).estimate == pytest.approx(0.5)
    assert pick(table, MEAN.format("a")).estimate == pytest.approx(2.5)
    assert pick(table, MEAN.format("b")).estimate == pytest.approx(3.0)
    assert pick(table, CHANGED).estimate == pytest.approx(0.75)
    assert pick(table, HIGHER.format("b")).estimate == pytest.approx(0.5)
    assert pick(table, LOWER.format("b")).estimate == pytest.approx(0.25)


def test_versions_argument_sets_the_direction():
    data = paired(effect=0.2)
    forward = ss.swap_test(data, "score", "version", item="item", n_perm=50, n_boot=20)
    backward = ss.swap_test(
        data,
        "score",
        "version",
        item="item",
        versions=("swapped", "original"),
        n_perm=50,
        n_boot=20,
    )
    assert pick(backward, EFFECT.format("original", "swapped")).estimate == pytest.approx(
        -pick(forward, EFFECT.format("swapped", "original")).estimate
    )


def test_a_planted_paired_effect_is_found():
    table = ss.swap_test(paired(effect=0.2), "score", "version", item="item", n_perm=2000)
    row = pick(table, EFFECT.format("swapped", "original"))
    assert row.estimate == pytest.approx(0.2, abs=0.07)
    assert row.ci_low > 0
    assert row.p_value == pytest.approx(1 / 2001)


def test_paired_test_rarely_fires_without_an_effect():
    # 200 simulated experiments with no effect: about 5% should fall below 0.05
    fired = 0
    for study in range(200):
        data = paired(n=80, seed=study)
        table = ss.swap_test(
            data, "score", "version", item="item", n_perm=400, n_boot=10, seed=study
        )
        fired += pick(table, EFFECT.format("swapped", "original")).p_value < 0.05
    assert fired / 200 < 0.10


def test_items_scored_once_are_left_out_and_repeats_are_averaged():
    data = pd.DataFrame(
        {
            "item": [1, 1, 1, 2, 2, 3],
            "version": ["a", "b", "b", "a", "b", "a"],
            "score": [1.0, 2.0, 4.0, 5.0, 5.0, 9.0],
        }
    )
    with pytest.warns(UserWarning):
        table = ss.swap_test(data, "score", "version", item="item", n_perm=20, n_boot=10)
    row = pick(table, EFFECT.format("b", "a"))
    # item 1: mean of 2 and 4 minus 1; item 2: no change; item 3 has no b
    assert row.estimate == pytest.approx(1.0)
    assert row.n == 2


def test_paired_cluster_is_read_per_item():
    data = paired()
    by_item = ss.swap_test(data, "score", "version", item="item", n_perm=20, n_boot=50)
    by_question = ss.swap_test(
        data, "score", "version", item="item", cluster="question", n_perm=20, n_boot=50
    )
    assert np.allclose(by_item["estimate"], by_question["estimate"])
    assert not np.allclose(by_item["ci_low"], by_question["ci_low"])


# ---------------------------------------------------------------- unpaired design


def test_unpaired_table_layout():
    data = unpaired()
    table = ss.swap_test(data, "score", "version", block="block", n_perm=50, n_boot=20)
    assert list(table["quantity"]) == [
        MEAN.format("original"),
        MEAN.format("swapped"),
        EFFECT.format("swapped", "original"),
    ]
    assert list(table["n"]) == [300, 300, 600]


def test_a_planted_unpaired_effect_is_found():
    data = unpaired(n=1200, effect=0.4)
    table = ss.swap_test(data, "score", "version", block="block", n_perm=1000, n_boot=300)
    row = pick(table, EFFECT.format("swapped", "original"))
    assert row.estimate == pytest.approx(0.4, abs=0.15)
    assert row.ci_low > 0
    assert row.p_value < 0.01


def test_unpaired_test_rarely_fires_without_an_effect():
    fired = 0
    for study in range(200):
        data = unpaired(n=120, seed=study)
        table = ss.swap_test(
            data, "score", "version", block="block", n_perm=300, n_boot=10, seed=study
        )
        fired += pick(table, EFFECT.format("swapped", "original")).p_value < 0.05
    assert fired / 200 < 0.10


def test_blocks_keep_a_block_difference_out_of_the_effect():
    # no effect of the version; the swapped version is common in the high-scoring block
    rng = np.random.default_rng(8)
    high = np.repeat([True, False], 500)
    swapped = rng.random(1000) < np.where(high, 0.8, 0.2)
    data = pd.DataFrame(
        {
            "block": np.where(high, "high", "low"),
            "version": np.where(swapped, "swapped", "original"),
            "score": np.where(high, 5.0, 1.0) + rng.normal(0, 0.5, 1000),
        }
    )
    pooled = ss.swap_test(data, "score", "version", n_perm=20, n_boot=20)
    blocked = ss.swap_test(data, "score", "version", block="block", n_perm=300, n_boot=100)
    name = EFFECT.format("swapped", "original")
    assert pick(pooled, name).estimate > 2
    assert pick(blocked, name).estimate == pytest.approx(0, abs=0.12)
    assert pick(blocked, name).p_value > 0.01


def test_a_block_with_one_version_is_left_out():
    data = pd.DataFrame(
        {
            "block": ["x"] * 4 + ["y"] * 3,
            "version": ["a", "a", "b", "b", "a", "a", "a"],
            "score": [1.0, 3.0, 4.0, 6.0, 100.0, 100.0, 100.0],
        }
    )
    with pytest.warns(UserWarning):
        table = ss.swap_test(data, "score", "version", block="block", n_perm=20, n_boot=10)
    row = pick(table, EFFECT.format("b", "a"))
    assert row.estimate == pytest.approx(3.0)
    assert row.n == 4


# ---------------------------------------------------------------- shared behavior


def test_same_seed_same_table():
    data = paired()
    options = dict(item="item", n_perm=100, n_boot=50)
    one = ss.swap_test(data, "score", "version", seed=5, **options)
    two = ss.swap_test(data, "score", "version", seed=5, **options)
    pd.testing.assert_frame_equal(one, two)


def test_bad_arguments_are_errors():
    data = paired(n=50)
    with pytest.raises(ValueError, match="columns not in data"):
        ss.swap_test(data, "score", "variant")
    with pytest.raises(ValueError, match="n_perm"):
        ss.swap_test(data, "score", "version", item="item", n_perm=0)
    with pytest.raises(ValueError, match="unpaired design"):
        ss.swap_test(data, "score", "version", item="item", block="question")
    with pytest.raises(ValueError, match="two different labels"):
        ss.swap_test(data, "score", "version", versions=("original",))
    with pytest.raises(ValueError, match="no rows with version"):
        ss.swap_test(data, "score", "version", versions=("original", "renamed"))
    with pytest.raises(ValueError, match="expected two versions"):
        ss.swap_test(pd.concat([data, data.assign(version="third")]), "score", "version")
    with pytest.raises(ValueError, match="scored in both"):
        ss.swap_test(data.assign(item=np.arange(len(data))), "score", "version", item="item")
    with pytest.raises(ValueError, match="at least one scored row"):
        ss.swap_test(
            data.assign(score=np.where(data["version"] == "swapped", np.nan, data["score"])),
            "score",
            "version",
            versions=("original", "swapped"),
        )


def test_version_labels_of_different_types_keep_their_order_of_appearance():
    data = pd.DataFrame({"version": ["new", 0] * 30, "score": np.tile([2.0, 1.0], 30)})
    table = ss.swap_test(data, "score", "version", n_perm=20, n_boot=10)
    assert pick(table, EFFECT.format(0, "new")).estimate == pytest.approx(-1.0)


def test_a_categorical_item_column_gives_the_same_table():
    data = paired(n=120)
    plain = ss.swap_test(data, "score", "version", item="item", cluster="question", n_boot=30)
    data["item"] = pd.Categorical(data["item"], categories=list(range(150)))
    categorical = ss.swap_test(data, "score", "version", item="item", cluster="question", n_boot=30)
    pd.testing.assert_frame_equal(plain, categorical)
