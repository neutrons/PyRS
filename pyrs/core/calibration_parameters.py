"""
The names of the calibration parameters a detector shift holds, in `DENEXDetectorShift`'s order: the keys of the
calibration JSON and of every calibration record.

A leaf module, so both `pyrs.core.instrument_geometry` and `pyrs.core.calibration` can import it at the top:
`pyrs.core.calibration` itself imports `instrument_geometry`.

Example:
    >>> len(SHIFT_PARAMETERS)
    7
"""

__all__ = ["SHIFT_PARAMETERS"]

SHIFT_PARAMETERS = ("Shift_x", "Shift_y", "Shift_z", "Rot_x", "Rot_y", "Rot_z", "TTH_0")
