"""Simulated scores for the tests. Nothing here comes from real raters or real judges."""

import numpy as np
import pandas as pd
import pytest


def _simulate(n=600, seed=0, human_noise=0.7, judge_noise=0.7, judge_shift=0.0, n_questions=None):
    """Scores on a 1 to 6 scale: each item's quality plus independent rating noise.

    ``human`` and ``human2`` are two raters with the same noise level; ``judge``
    has its own noise level and an optional constant shift. With ``n_questions``
    set, items are spread over that many questions and every rating of an item
    is moved by an error shared within its question.
    """
    rng = np.random.default_rng(seed)
    quality = rng.normal(3.5, 1.0, n)
    table = pd.DataFrame({"item": np.arange(n)})
    shared = np.zeros(n)
    if n_questions is not None:
        table["question"] = rng.integers(0, n_questions, n)
        shared = rng.normal(0, 1.0, n_questions)[table["question"].to_numpy()]

    def rate(noise, shift=0.0, question_error=0.0):
        raw = quality + shift + question_error + rng.normal(0, noise, n)
        return np.clip(np.rint(raw), 1, 6)

    table["human"] = rate(human_noise)
    table["human2"] = rate(human_noise)
    table["judge"] = rate(judge_noise, judge_shift, shared)
    return table


def _simulate_groups(
    n=6000,
    seed=0,
    quality_gap=1.0,
    judge_bias=0.0,
    human_noise=0.6,
    judge_noise=0.5,
    focal_share=0.3,
    step=0.5,
):
    """Two groups whose average quality differs by ``quality_gap`` (focal lower).

    Quality has standard deviation 1 within each group. ``human`` and ``human2``
    are quality plus independent rating noise, rounded to ``step``. ``judge`` is
    quality plus ``judge_bias`` for the focal group plus its own noise.
    """
    rng = np.random.default_rng(seed)
    focal = rng.random(n) < focal_share
    quality = rng.normal(0, 1.0, n) - quality_gap * focal

    def human():
        return np.round((quality + rng.normal(0, human_noise, n)) / step) * step

    return pd.DataFrame(
        {
            "group": np.where(focal, "focal", "reference"),
            "human": human(),
            "human2": human(),
            "judge": quality + judge_bias * focal + rng.normal(0, judge_noise, n),
        }
    )


@pytest.fixture
def simulate():
    return _simulate


@pytest.fixture
def simulate_groups():
    return _simulate_groups
