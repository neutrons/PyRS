"""
The errors a calibration carries: a one-sigma error >= 0, or one of two markers.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> check_error("Shift_x", UNKNOWN_ERROR)
"""

import math
from typing import Dict, List, Mapping, Tuple

__all__ = ["DEFAULT_ERROR", "UNKNOWN_ERROR", "check_error", "usable_errors"]

DEFAULT_ERROR = -1.0  # not refined (or held): the nominal calibration's errors
UNKNOWN_ERROR = -2.0  # refined, but the error could not be determined or was lost


def check_error(name: str, error: float) -> None:
    """Refuse an error that is neither a one-sigma error nor a marker.

    A NaN or infinite error is refused here: a record states its errors. :func:`usable_errors` takes such an error as
    -2 (unknown) when a calibration is read, before the record is built.

    Args:
        name: What the error belongs to, for the message (e.g. ``"Shift_x"``).
        error: The error.

    Raises:
        ValueError: If `error` is not finite, or negative other than -1 (not refined) or -2 (unknown).
    """
    if not math.isfinite(error) or (error < 0 and error not in (DEFAULT_ERROR, UNKNOWN_ERROR)):
        raise ValueError(f"{name} error must be >= 0, -1 (not refined) or -2 (unknown), got {error}")


def usable_errors(errors: Mapping[str, float], *, where: str) -> Tuple[Dict[str, float], List[str]]:
    """The errors a calibration states, as PyRS records them: the one rule every reader of a calibration uses.

    A NaN or infinite error (e.g. from a singular covariance) is one the refinement could not determine: it becomes
    -2 (unknown). The caller reports the parameters it applies to.

    Args:
        errors: The errors by parameter name.
        where: The file they were read from, for the message.

    Returns:
        (the errors, with every non-finite one replaced by -2; the names of the parameters replaced)

    Raises:
        ValueError: If an error is a negative other than -1 (not refined) or -2 (unknown), naming the file.
    """
    usable = {name: float(error) for name, error in errors.items()}
    undetermined = [name for name, error in usable.items() if not math.isfinite(error)]
    usable.update({name: UNKNOWN_ERROR for name in undetermined})
    for name, error in usable.items():
        try:
            check_error(name, error)
        except ValueError as unusable:
            raise ValueError(f"{where}: {unusable}") from None
    return usable, undetermined
