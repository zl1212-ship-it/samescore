"""Tests for the cluster bootstrap helpers."""

import numpy as np
import pytest

from samescore.resample import cluster_multipliers, percentile_interval


def test_rows_in_one_cluster_share_a_multiplier():
    clusters = np.array(["a", "a", "b", "c", "c", "c"])
    for multipliers in cluster_multipliers(clusters, n_boot=50, seed=1):
        assert multipliers[0] == multipliers[1]
        assert multipliers[3] == multipliers[4] == multipliers[5]


def test_each_resample_draws_as_many_clusters_as_there_are():
    clusters = np.array([10, 10, 20, 30, 30, 40])
    first_row_of_each = [0, 2, 3, 5]
    for multipliers in cluster_multipliers(clusters, n_boot=50, seed=2):
        assert multipliers[first_row_of_each].sum() == 4


def test_same_seed_same_resamples():
    clusters = np.arange(30)
    one = list(cluster_multipliers(clusters, n_boot=5, seed=7))
    two = list(cluster_multipliers(clusters, n_boot=5, seed=7))
    other = list(cluster_multipliers(clusters, n_boot=5, seed=8))
    assert all((a == b).all() for a, b in zip(one, two))
    assert any((a != b).any() for a, b in zip(one, other))


def test_number_of_resamples():
    assert len(list(cluster_multipliers(np.arange(4), n_boot=12))) == 12


def test_missing_cluster_labels_are_an_error():
    with pytest.raises(ValueError):
        cluster_multipliers(np.array(["a", None, "b"], dtype=object), n_boot=3)


def test_percentile_interval():
    low, high = percentile_interval(np.arange(101), level=0.9)
    assert (low, high) == pytest.approx((5.0, 95.0))


def test_percentile_interval_leaves_out_undefined_draws():
    low, high = percentile_interval([np.nan, 1.0, 2.0, 3.0, np.nan], level=0.5)
    assert (low, high) == pytest.approx((1.5, 2.5))
    assert all(np.isnan(percentile_interval([np.nan, np.nan])))
