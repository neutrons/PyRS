"""The errors a calibration carries: one-sigma errors or the -1 / -2 markers (#1163 review)"""

import pytest

from pyrs.core.calibration_errors import DEFAULT_ERROR, UNKNOWN_ERROR, check_error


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
