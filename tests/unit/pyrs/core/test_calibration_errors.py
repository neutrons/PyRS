"""The errors a calibration carries: one-sigma errors or the -1 / -2 markers (#1163 review)"""

import math

import pytest

from pyrs.core.calibration_errors import DEFAULT_ERROR, UNKNOWN_ERROR, check_error, usable_errors


@pytest.mark.parametrize("error", [0.0, 1e-4, DEFAULT_ERROR, UNKNOWN_ERROR])
def test_check_error_accepts(error):
    # Act / Assert - no exception
    check_error("Shift_x", error)


@pytest.mark.parametrize("error", [float("nan"), float("inf"), -float("inf"), -0.5, -3.0])
def test_check_error_unusable_raises(error):
    # Act / Assert
    with pytest.raises(
        ValueError, match=f"Shift_x error must be >= 0, -1 \\(not refined\\) or -2 \\(unknown\\), got {error}"
    ):
        check_error("Shift_x", error)


def test_usable_errors_replaces_non_finite():
    """An error the refinement could not determine is unknown (-2), and named for the caller to report"""
    # Act
    errors, undetermined = usable_errors(
        {"Shift_x": 0.1, "Rot_y": math.nan, "TTH_0": -1.0, "Lambda": math.inf}, where="cal.json"
    )

    # Assert
    assert errors == {"Shift_x": 0.1, "Rot_y": UNKNOWN_ERROR, "TTH_0": -1.0, "Lambda": UNKNOWN_ERROR}
    assert undetermined == ["Rot_y", "Lambda"]


def test_usable_errors_negative_raises():
    # Act / Assert
    with pytest.raises(ValueError, match="cal.json: Shift_x error must be .* got -0.5"):
        usable_errors({"Shift_x": -0.5}, where="cal.json")
