from enum import Enum

__all__ = ["MonoSetting"]


class MonoSetting(Enum):
    """The monochromator settings: each one's nominal wavelength and the ``mrot`` range that selects it.

    Every setting is its own member, also where two share a nominal wavelength (Si333 and Si511): they are
    different monochromators, so they were made distinct (#1141 review). Before, Si511 was an alias of Si333, so a
    run on Si511 was reported as Si333.

    Example:
        >>> MonoSetting.getFromRotation(0.0)
        <MonoSetting.Si511: (1.452, (-4.0, 1.0))>
        >>> float(MonoSetting.Si511)
        1.452
    """

    # (nominal wavelength in angstrom, (low, high) mrot range in degrees, both bounds excluded)
    Si333 = (1.452, (-41.0, -38.0))
    Si511 = (1.452, (-4.0, 1.0))
    Si422 = (1.540, (-25.0, -14.0))
    Si331 = (1.731, (-175.0, -166.0))
    Si400 = (1.886, (12.0, 18.0))
    Si311 = (2.275, (-13.5, -6.0))
    Si220 = (2.667, (-200.0, -177.0))

    def __str__(self):
        """The label of the peak"""
        return self.name

    def __float__(self):
        """The nominal wavelength"""
        return self.wavelength

    @property
    def wavelength(self) -> float:
        """The nominal wavelength (angstrom)."""
        return self.value[0]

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
    def reflection_from_rotation(mrot) -> str:
        """The name of the monochromator setting whose ``mrot`` range holds `mrot` (#1141 review).

        Args:
            mrot: The monochromator rotation (degrees).

        Returns:
            The setting's name, e.g. ``"Si511"``.

        Raises:
            ValueError: If `mrot` is in no setting's range.
        """
        for setting in MonoSetting:
            low, high = setting.value[1]
            if low < mrot < high:
                return setting.name
        raise ValueError("Unable to determine monosetting from the monochromator rotation angle {}".format(mrot))

    @staticmethod
    def getFromRotation(mrot):
        """The ``mrot`` (monochromator rotation) log in the NeXus file can be converted into a specific wavelength"""
        return MonoSetting[MonoSetting.reflection_from_rotation(mrot)]
