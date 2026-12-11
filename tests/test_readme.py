"""The examples in the README are run here, so the printed tables cannot go stale."""

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).parent.parent / "README.md"
BLOCK = re.compile(r"```(python)?\n(.*?)```", flags=re.DOTALL)
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def examples():
    """Pair every python block in the README with the output block right after it."""
    blocks = BLOCK.findall(README.read_text())
    return [
        (code, blocks[i + 1][1])
        for i, (language, code) in enumerate(blocks[:-1])
        if language == "python" and blocks[i + 1][0] != "python"
    ]


def test_the_readme_has_examples():
    assert len(examples()) == 4


@pytest.mark.parametrize("code, shown", examples())
def test_readme_example_prints_the_table_shown(code, shown):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})

    expected, actual = shown.split(), printed.getvalue().split()
    assert len(actual) == len(expected)
    for want, got in zip(expected, actual):
        if NUMBER.match(want):
            assert float(got) == pytest.approx(float(want), abs=0.002)
        else:
            assert got == want
