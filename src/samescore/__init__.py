"""samescore: checks for AI judges against human ratings."""

from importlib.metadata import version

from samescore import metrics, resample
from samescore.agreement import agreement
from samescore.decisions import decisions
from samescore.equal_score import equal_score
from samescore.raters import pair_ratings
from samescore.swap import assign, swap_test

__version__ = version("samescore")

__all__ = [
    "agreement",
    "assign",
    "decisions",
    "equal_score",
    "metrics",
    "pair_ratings",
    "resample",
    "swap_test",
]
