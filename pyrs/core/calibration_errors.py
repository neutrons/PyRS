"""
The errors a calibration carries: a one-sigma error >= 0, or one of two markers.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> check_error("Shift_x", UNKNOWN_ERROR)
"""

import math

__all__ = ["DEFAULT_ERROR", "UNKNOWN_ERROR", "check_error"]

DEFAULT_ERROR = -1.0  # not refined (or held): the nominal calibration's errors
UNKNOWN_ERROR = -2.0  # refined, but the error could not be determined or was lost


def check_error(name: str, error: float) -> None:
    """Refuse an error that is neither a one-sigma error nor a marker.

    A NaN or infinite error is refused here: a record states its errors. Loading a calibration file takes such an
    error as -2 (unknown) before the record is built (`HidraSetup.load_calibration_file`, #1163 review).

    Args:
        name: What the error belongs to, for the message (e.g. ``"Shift_x"``).
        error: The error.

    Raises:
        ValueError: If `error` is not finite, or negative other than -1 (not refined) or -2 (unknown).
    """
    if not math.isfinite(error) or (error < 0 and error not in (DEFAULT_ERROR, UNKNOWN_ERROR)):
        raise ValueError(f"{name} error must be >= 0, -1 (not refined) or -2 (unknown), got {error}")
