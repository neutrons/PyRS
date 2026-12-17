"""
The refinement status a calibration carries: the optimizer's exit code, a whole number.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> exit_code(1.0)
    1
"""

from typing import Any

import numpy as np

__all__ = ["EXIT_CODES", "exit_code"]

EXIT_CODES = range(-1, 5)  # scipy.optimize.least_squares' status


def exit_code(status: Any) -> int:
    """An optimizer exit code as an int: a fractional number (e.g. 1.7) is refused, never truncated.

    PyRS writes the status as one of scipy's least-squares codes, -1 to 4 (-1 also where nothing was refined), so
    anything else comes only from a damaged or edited file, and must not pass as a normal refinement.

    Args:
        status: The stored status, e.g. ``1`` or ``1.0``.

    Returns:
        The status as an int.

    Raises:
        ValueError: If `status` is a number that is not whole or not a code from -1 to 4, or text that is not a whole
            number.
        TypeError: If `status` is not a number (e.g. None, or a bool).
        OverflowError: If `status` is infinite.
    """
    if isinstance(status, (bool, np.bool_)):
        raise TypeError(f"calibration status must be a number, got {status!r}")
    code = int(status)
    if float(code) != float(status):
        raise ValueError(f"calibration status must be a whole number, got {status!r}")
    if code not in EXIT_CODES:
        raise ValueError(f"calibration status must be from {EXIT_CODES[0]} to {EXIT_CODES[-1]}, got {status!r}")
    return code
