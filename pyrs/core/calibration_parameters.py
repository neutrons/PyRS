"""
The names of the calibration parameters a detector shift holds, in `DENEXDetectorShift`'s order: the keys of the
calibration JSON. A calibration record holds the first six (`RECORD_PARAMETERS`): PyRS 3.0 has no 2theta_0 in
a calibration (#1197), and refuses to apply one that is not 0.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> len(SHIFT_PARAMETERS)
    7
"""

__all__ = ["SHIFT_PARAMETERS", "RECORD_PARAMETERS", "check_no_two_theta_0"]

SHIFT_PARAMETERS = ("Shift_x", "Shift_y", "Shift_z", "Rot_x", "Rot_y", "Rot_z", "TTH_0")
RECORD_PARAMETERS = SHIFT_PARAMETERS[:-1]


def check_no_two_theta_0(two_theta_0: float, *, where: str) -> None:
    """Refuse a calibration whose 2theta_0 would be applied: PyRS 3.0 does not use it.

    Args:
        two_theta_0: The calibration's 2theta_0 (degrees).
        where: The calibration file or source, for the error message.

    Raises:
        ValueError: If `two_theta_0` is not 0, naming `where` and the value.
    """
    if two_theta_0 != 0.0:
        raise ValueError(
            f"{where}: 2theta_0 (TTH_0) is {two_theta_0} degrees; PyRS 3.0 does not apply a 2theta_0. "
            "Calibrate again with PyRS 3.0, or reduce with PyRS 2.x"
        )
