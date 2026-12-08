"""Unit tests for `pyrs.core.calibration_status`."""

import json

import pytest

from pyrs.core.calibration_status import exit_code


@pytest.mark.parametrize(
    "status, expected", [(1, 1), (1.0, 1), (-1, -1), ("2", 2)], ids=["int", "whole-float", "negative", "text"]
)
def test_exit_code_whole_number(status, expected):
    """A whole status is kept, whatever type stores it"""
    # Act
    code = exit_code(status)

    # Assert
    assert code == expected and isinstance(code, int)


def test_exit_code_fraction_raises():
    """1.7 is refused, never truncated to 1 (#1163 code review)"""
    # Act / Assert
    with pytest.raises(ValueError, match="calibration status must be a whole number, got 1.7"):
        exit_code(1.7)


@pytest.mark.parametrize(
    "status, error",
    [(None, TypeError), ("1.7", ValueError), (json.loads("1e309"), OverflowError)],
    ids=["none", "fractional-text", "infinite"],
)
def test_exit_code_not_a_number_raises(status, error):
    """A status that is no number at all raises as int() does"""
    # Act / Assert
    with pytest.raises(error):
        exit_code(status)
