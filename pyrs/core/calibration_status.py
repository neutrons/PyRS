"""
The refinement status a calibration carries: the optimizer's exit code, a whole number.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> exit_code(1.0)
    1
"""

from typing import Any

__all__ = ["exit_code"]


def exit_code(status: Any) -> int:
    """An optimizer exit code as an int: a fractional number (e.g. 1.7) is refused, never truncated.

    PyRS writes the status as a whole number (scipy's least-squares codes -1 to 4), so a fractional one comes only
    from a damaged or edited file, and truncating it would label it a normal refinement.

    Args:
        status: The stored status, e.g. ``1`` or ``1.0``.

    Returns:
        The status as an int.

    Raises:
        ValueError: If `status` is a number that is not whole, or text that is not a whole number.
        TypeError: If `status` is not a number (e.g. None).
        OverflowError: If `status` is infinite.
    """
    code = int(status)
    if float(code) != float(status):
        raise ValueError(f"calibration status must be a whole number, got {status!r}")
    return code
