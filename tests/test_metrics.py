"""Tests for the agreement statistics, on small made-up and simulated scores."""

import numpy as np
import pytest

from samescore import metrics

ALL = [
    metrics.exact_agreement,
    metrics.adjacent_agreement,
    metrics.cohen_kappa,
    metrics.quadratic_kappa,
    metrics.pearson,
    metrics.mean_difference,
    metrics.rmse,
    metrics.standardized_difference,
]


@pytest.fixture
def scores():
    rng = np.random.default_rng(3)
    first = rng.integers(1, 7, 400)
    second = np.clip(first + rng.integers(-2, 3, 400), 1, 6)
    return first, second


def test_exact_agreement_counts_identical_scores():
    assert metrics.exact_agreement([1, 2, 3], [1, 2, 4]) == pytest.approx(2 / 3)


def test_exact_agreement_uses_weights():
    assert metrics.exact_agreement([1, 2, 3], [1, 2, 4], weights=[1, 1, 2]) == pytest.approx(0.5)


def test_adjacent_agreement_respects_the_tolerance():
    first, second = [1, 2, 3, 4], [1, 3, 5, 1]
    assert metrics.adjacent_agreement(first, second) == pytest.approx(0.5)
    assert metrics.adjacent_agreement(first, second, tolerance=2) == pytest.approx(0.75)


def test_adjacent_agreement_on_a_half_point_scale():
    assert metrics.adjacent_agreement([1.1, 3.0], [2.1, 4.0], tolerance=1) == 1.0
    assert metrics.adjacent_agreement([2.0, 3.0], [2.5, 4.0], tolerance=0.5) == pytest.approx(0.5)


def test_kappa_by_hand():
    # observed agreement 3/4; chance agreement 0.5 * 0.25 + 0.5 * 0.75 = 0.5
    assert metrics.cohen_kappa([1, 1, 2, 2], [1, 2, 2, 2]) == pytest.approx(0.5)


def test_quadratic_kappa_from_the_confusion_matrix(scores):
    # the textbook formula: 1 - sum(weights * observed) / sum(weights * expected)
    first, second = scores
    points = np.arange(1, 7)
    observed = np.array([[np.mean((first == i) & (second == j)) for j in points] for i in points])
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    penalty = (points[:, None] - points[None, :]) ** 2
    by_matrix = 1 - (penalty * observed).sum() / (penalty * expected).sum()
    assert metrics.quadratic_kappa(first, second) == pytest.approx(by_matrix)


def test_kappas_match_scikit_learn(scores):
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    first, second = scores
    labels = list(range(1, 7))
    plain = sklearn_metrics.cohen_kappa_score(first, second, labels=labels)
    quadratic = sklearn_metrics.cohen_kappa_score(first, second, labels=labels, weights="quadratic")
    assert metrics.cohen_kappa(first, second) == pytest.approx(plain, abs=1e-10)
    assert metrics.quadratic_kappa(first, second) == pytest.approx(quadratic, abs=1e-10)


def test_quadratic_kappa_uses_score_distances_on_a_scale_with_a_gap():
    # no item got a 3, so 2 and 4 are still two points apart
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    first = np.array([1, 2, 2, 4, 4, 5, 1, 5])
    second = np.array([1, 4, 2, 2, 4, 5, 2, 4])
    full_scale = sklearn_metrics.cohen_kappa_score(
        first, second, labels=[1, 2, 3, 4, 5], weights="quadratic"
    )
    assert metrics.quadratic_kappa(first, second) == pytest.approx(full_scale, abs=1e-10)


def test_identical_scores_agree_perfectly(scores):
    first, _ = scores
    assert metrics.exact_agreement(first, first) == 1.0
    assert metrics.cohen_kappa(first, first) == pytest.approx(1.0)
    assert metrics.quadratic_kappa(first, first) == pytest.approx(1.0)
    assert metrics.pearson(first, first) == pytest.approx(1.0)
    assert metrics.rmse(first, first) == 0.0


def test_unrelated_scores_have_kappa_near_zero():
    rng = np.random.default_rng(11)
    first, second = rng.integers(1, 7, 20000), rng.integers(1, 7, 20000)
    assert abs(metrics.cohen_kappa(first, second)) < 0.02
    assert abs(metrics.quadratic_kappa(first, second)) < 0.02


def test_pearson_matches_numpy(scores):
    first, second = scores
    assert metrics.pearson(first, second) == pytest.approx(np.corrcoef(first, second)[0, 1])


def test_differences_are_second_minus_first():
    first, second = np.array([2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0])
    assert metrics.mean_difference(first, second) == pytest.approx(1.0)
    assert metrics.mean_difference(second, first) == pytest.approx(-1.0)
    assert metrics.rmse(first, second) == pytest.approx(1.0)
    # both sets have variance 2/3, so one point is 1 / sqrt(2/3) standard deviations
    assert metrics.standardized_difference(first, second) == pytest.approx(np.sqrt(1.5))


@pytest.mark.parametrize("metric", ALL)
def test_whole_number_weights_equal_repeated_rows(metric, scores):
    first, second = scores
    weights = np.random.default_rng(5).integers(0, 4, len(first))
    repeated = metric(np.repeat(first, weights), np.repeat(second, weights))
    assert metric(first, second, weights=weights) == pytest.approx(repeated)


def test_constant_scores_give_not_a_number():
    same = [3, 3, 3, 3]
    assert np.isnan(metrics.cohen_kappa(same, same))
    assert np.isnan(metrics.quadratic_kappa(same, same))
    assert np.isnan(metrics.pearson(same, [1, 2, 3, 4]))
    assert np.isnan(metrics.standardized_difference(same, same))


@pytest.mark.parametrize("metric", ALL)
def test_all_zero_weights_give_not_a_number(metric):
    assert np.isnan(metric([1, 2, 3], [1, 2, 4], weights=[0, 0, 0]))


@pytest.mark.parametrize("metric", ALL)
def test_bad_input_is_an_error(metric):
    with pytest.raises(ValueError):
        metric([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        metric([1, 2, np.nan], [1, 2, 3])
    with pytest.raises(ValueError):
        metric([1, 2, 3], [1, 2, 3], weights=[1, -1, 1])
    with pytest.raises(ValueError):
        metric([1, 2, 3], [1, 2, 3], weights=[1, 1])
    with pytest.raises(ValueError):
        metric([1, 2, np.inf], [1, 2, 3])
    with pytest.raises(ValueError):
        metric([1, 2, 3], [1, 2, 3], weights=[1, np.inf, 1])
