from enum import StrEnum
from typing import Tuple

__all__ = ["MonoSetting"]


class MonoSetting(StrEnum):
    """The monochromator settings. Each member's value is the name files store and the calibration hash includes, so
    it never changes.

    Every setting is its own member, also where two share a nominal wavelength (Si333 and Si511): they are
    different monochromators.

    Example:
        >>> MonoSetting.getFromRotation(0.0)
        <MonoSetting.Si511: 'Si511'>
        >>> float(MonoSetting.Si511)
        1.452
    """

    Si333 = "Si333"
    Si511 = "Si511"
    Si422 = "Si422"
    Si331 = "Si331"
    Si400 = "Si400"
    Si311 = "Si311"
    Si220 = "Si220"

    def __float__(self) -> float:
        """The nominal wavelength"""
        return self.wavelength

    @property
    def wavelength(self) -> float:
        """The nominal wavelength (angstrom)."""
        return _NOMINAL_WAVELENGTH[self]

    @property
    def mrot_range(self) -> Tuple[float, float]:
        """The (low, high) ``mrot`` range that selects the setting (degrees), both bounds excluded."""
        return _MROT_RANGE[self]

    @staticmethod
    def getFromIndex(index):
        """The ``MonoSetting`` log in the Nexus file holds an index into this ordered array"""
        index = int(index)
        settings = [
            MonoSetting.Si333,
            MonoSetting.Si511,
            MonoSetting.Si422,
            MonoSetting.Si331,
            MonoSetting.Si400,
            MonoSetting.Si311,
            MonoSetting.Si220,
        ]
        if index < 0 or index >= len(settings):
            raise IndexError("Index must be between 0 and {} (supplied index={})".format(len(settings) - 1, index))
        return settings[index]

    @staticmethod
    def getFromRotation(mrot) -> "MonoSetting":
        """The monochromator setting whose ``mrot`` range holds `mrot`.

        Args:
            mrot: The monochromator rotation (degrees), as the NeXus file's ``mrot`` log holds it.

        Returns:
            The setting.

        Raises:
            ValueError: If `mrot` is in no setting's range.
        """
        for setting in MonoSetting:
            low, high = setting.mrot_range
            if low < mrot < high:
                return setting
        raise ValueError(f"Unable to determine monosetting from the monochromator rotation angle {mrot}")


_NOMINAL_WAVELENGTH = {  # angstrom
    MonoSetting.Si333: 1.452,
    MonoSetting.Si511: 1.452,
    MonoSetting.Si422: 1.540,
    MonoSetting.Si331: 1.731,
    MonoSetting.Si400: 1.886,
    MonoSetting.Si311: 2.275,
    MonoSetting.Si220: 2.667,
}
_MROT_RANGE = {  # degrees
    MonoSetting.Si333: (-41.0, -38.0),
    MonoSetting.Si511: (-4.0, 1.0),
    MonoSetting.Si422: (-25.0, -14.0),
    MonoSetting.Si331: (-175.0, -166.0),
    MonoSetting.Si400: (12.0, 18.0),
    MonoSetting.Si311: (-13.5, -6.0),
    MonoSetting.Si220: (-200.0, -177.0),
}
