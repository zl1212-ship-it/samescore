"""Tests for the pure helpers of the MT-Bench example (no data and no model calls)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).parent.parent / "examples" / "mtbench" / "mtbench.py"


@pytest.fixture(scope="module")
def mtbench():
    spec = importlib.util.spec_from_file_location("mtbench", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_winner_reads_the_verdict_marker(mtbench):
    assert mtbench.parse_winner("A is clearer. [[A]]") == "A"
    assert mtbench.parse_winner("Both miss the point, B less so.\n\n[[B]]") == "B"
    assert mtbench.parse_winner("Equally good. [[C]]") == "tie"
    assert mtbench.parse_winner("I prefer A.") == "error"


def test_parse_winner_takes_the_last_tag(mtbench):
    reply = "I must answer [[A]] or [[B]]. Weighing both, they are even.\n\n[[C]]"
    assert mtbench.parse_winner(reply) == "tie"


def test_verdict_is_taken_from_the_side_of_m1(mtbench):
    assert mtbench.verdict_for_m1("A", "m1") == 1
    assert mtbench.verdict_for_m1("B", "m1") == -1
    assert mtbench.verdict_for_m1("A", "m2") == -1
    assert mtbench.verdict_for_m1("B", "m2") == 1
    assert mtbench.verdict_for_m1("tie", "m2") == 0
    assert np.isnan(mtbench.verdict_for_m1("error", "m1"))


def test_the_original_rule_checks_a_then_b_then_c(mtbench):
    reply = "I must answer [[A]] or [[B]]. Weighing both, they are even.\n\n[[C]]"
    assert mtbench.original_rule(reply) == "A"
    assert mtbench.original_rule("Close call. [[C]]") == "tie"
    assert mtbench.original_rule("no tag") == "error"
