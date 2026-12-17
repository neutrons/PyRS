from pyrs.core import MonoSetting  # type: ignore
import pytest


def test_monosetting_from_index():
    for index, mono_exp in enumerate(
        [
            MonoSetting.Si333,
            MonoSetting.Si511,
            MonoSetting.Si422,
            MonoSetting.Si331,
            MonoSetting.Si400,
            MonoSetting.Si311,
            MonoSetting.Si220,
        ]
    ):
        mono_obs = MonoSetting.getFromIndex(index)
        assert mono_obs == mono_exp

    with pytest.raises(IndexError):
        MonoSetting.getFromIndex(-1)

    with pytest.raises(IndexError):
        MonoSetting.getFromIndex(7)


def test_monosetting_from_rotation():
    monosetting = MonoSetting.getFromRotation(-182.0)
    assert monosetting == MonoSetting.Si220

    with pytest.raises(ValueError):
        monosetting.getFromRotation(178)


def test_monosetting_conversions():
    assert str(MonoSetting.Si422) == "Si422"
    assert float(MonoSetting.Si422) == 1.540


# the ranges of getFromRotation's earlier if-chain (exclusive bounds), which the members' table must keep
EARLIER_RANGES = {
    "Si333": (-41.0, -38.0),
    "Si511": (-4.0, 1.0),
    "Si422": (-25.0, -14.0),
    "Si331": (-175.0, -166.0),
    "Si400": (12.0, 18.0),
    "Si311": (-13.5, -6.0),
    "Si220": (-200.0, -177.0),
}


# each setting's nominal wavelength (angstrom): a calibration's hash and every uncalibrated reduction depend on it
NOMINAL_WAVELENGTHS = {
    "Si333": 1.452,
    "Si511": 1.452,
    "Si422": 1.540,
    "Si331": 1.731,
    "Si400": 1.886,
    "Si311": 2.275,
    "Si220": 2.667,
}


def test_nominal_wavelengths_are_unchanged():
    # Act / Assert
    assert {setting.name: setting.wavelength for setting in MonoSetting} == NOMINAL_WAVELENGTHS


@pytest.mark.parametrize("name, bounds", EARLIER_RANGES.items(), ids=list(EARLIER_RANGES))
def test_rotation_ranges_are_unchanged(name, bounds):
    """Each setting is selected inside its earlier range and not at its bounds (#1141 review)"""
    # Arrange
    low, high = bounds

    # Act
    inside = [MonoSetting.getFromRotation(mrot) for mrot in (low + 1e-6, (low + high) / 2, high - 1e-6)]

    # Assert
    assert inside == [MonoSetting[name]] * 3
    for bound in bounds:
        with pytest.raises(ValueError, match="Unable to determine monosetting"):
            MonoSetting.getFromRotation(bound)


def test_si511_is_not_si333():
    """Si511 is its own setting, with Si333's nominal wavelength (#1141 review): it used to be an alias"""
    # Act
    si333, si511 = MonoSetting.getFromRotation(-40.0), MonoSetting.getFromRotation(0.0)

    # Assert
    assert si333 is not si511 and str(si511) == "Si511"
    assert float(si333) == float(si511) == 1.452
    assert set(MonoSetting.__members__) == {setting.name for setting in MonoSetting}  # no member is an alias


@pytest.mark.parametrize("name", list(EARLIER_RANGES))
def test_value_is_the_stored_name(name):
    """Files store the value and the calibration hash includes it: it is the setting's name, also when formatted"""
    # Act
    setting = MonoSetting(name)

    # Assert
    assert setting.value == setting.name == f"{setting}" == name
    assert float(setting) == setting.wavelength > 1.0  # float() gives the wavelength, not the parsed text


if __name__ == "__main__":
    pytest.main([__file__])
