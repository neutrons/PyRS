#!/usr/bin/python
# Unit test for classes and methods that will be used in instrument geometry calibration
import os
import pytest
from pyrs.utilities import calibration_file_io
import copy
import json
import datetime


@pytest.mark.parametrize("status", [-1, -4])
def test_check_calibration_status_negative_status_raises(status):
    """Test that a negative Status (unconverged or never-refined calibration) is rejected"""
    # Arrange - status already provided by parametrize

    # Act / Assert
    with pytest.raises(RuntimeError, match="never successfully refined"):
        calibration_file_io.check_calibration_status(status)


@pytest.mark.parametrize("status", [0, 1, 3])
def test_check_calibration_status_nonnegative_status_ok(status):
    """Test that a non-negative Status (a completed optimizer run) passes without error"""
    # Arrange - status already provided by parametrize

    # Act
    calibration_file_io.check_calibration_status(status)

    # Assert - no exception raised


def _calibration_dict(*, drop=(), **overrides):
    """A calibration dictionary with every key the writer produces, but ``drop`` and with ``overrides`` applied."""
    calibration = {
        "Shift_x": 0.001,
        "Shift_y": -0.002,
        "Shift_z": 0.003,
        "Rot_x": 0.1,
        "Rot_y": -0.2,
        "Rot_z": 0.3,
        "Lambda": 1.54,
        "error_Shift_x": 1e-4,
        "error_Shift_y": 2e-4,
        "error_Shift_z": 3e-4,
        "error_Rot_x": 0.01,
        "error_Rot_y": 0.02,
        "error_Rot_z": 0.03,
        "error_Lambda": 1e-4,
        "Status": 1.0,
    }
    calibration.update(overrides)
    for key in drop:
        del calibration[key]
    return calibration


def _write_calibration(path, *, drop=(), **overrides):
    """A calibration JSON of :func:`_calibration_dict`; returns its file name."""
    path.write_text(json.dumps(_calibration_dict(drop=drop, **overrides)))
    return str(path)


def test_read_tth0_written_as_tth_0(tmp_path):
    """Regression (#1021): the writer stores 2theta_0 as TTH_0; the reader used to ignore it (0)"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", TTH_0=0.25, error_TTH_0=0.01)

    # Act
    shift, shift_error, _, _, _ = calibration_file_io.read_calibration_json_file(calibration_file)

    # Assert
    assert shift.two_theta_0 == pytest.approx(0.25)
    assert shift_error.two_theta_0 == pytest.approx(0.01)
    assert shift.rotation_y == pytest.approx(-0.2)


def test_read_legacy_two_theta_0(tmp_path):
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", two_theta_0=-0.15, error_two_theta_0=0.02)

    # Act
    shift, shift_error, _, _, _ = calibration_file_io.read_calibration_json_file(calibration_file)

    # Assert
    assert shift.two_theta_0 == pytest.approx(-0.15)
    assert shift_error.two_theta_0 == pytest.approx(0.02)


def test_conflicting_tth0_keys_raises(tmp_path):
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", TTH_0=0.25, two_theta_0=0.0)

    # Act / Assert
    with pytest.raises(ValueError, match="TTH_0"):
        calibration_file_io.read_calibration_json_file(calibration_file)


def test_missing_tth0_reads_as_zero(tmp_path):
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json")

    # Act
    shift, shift_error, _, _, _ = calibration_file_io.read_calibration_json_file(calibration_file)

    # Assert
    assert shift.two_theta_0 == 0
    assert shift_error.two_theta_0 == -1


def test_tth0_without_its_error_still_loads(tmp_path):
    # Arrange - TTH_0 used to be ignored, so such a file loaded before #1021 and must still load
    calibration_file = _write_calibration(tmp_path / "cal.json", TTH_0=0.1)

    # Act
    shift, shift_error, _, _, _ = calibration_file_io.read_calibration_json_file(calibration_file)

    # Assert
    assert shift.two_theta_0 == pytest.approx(0.1)
    assert shift_error.two_theta_0 == -1


def test_round_trip_keeps_nonzero_tth0(tmp_path):
    """What write_calibration_to_json writes, read_calibration_json_file must read back"""
    # Arrange
    source = _write_calibration(tmp_path / "in.json", TTH_0=-0.4, error_TTH_0=0.05)
    shift, shift_error, wavelength, wavelength_error, status = calibration_file_io.read_calibration_json_file(source)
    target = str(tmp_path / "out.json")

    # Act
    calibration_file_io.write_calibration_to_json(shift, shift_error, wavelength, wavelength_error, status, target)
    reread, reread_error, _, _, _ = calibration_file_io.read_calibration_json_file(target)

    # Assert
    assert json.loads(open(target).read())["TTH_0"] == pytest.approx(-0.4)
    assert reread.two_theta_0 == pytest.approx(-0.4)
    assert reread_error.two_theta_0 == pytest.approx(0.05)


@pytest.mark.parametrize("wavelength", [0.0, -1.5, float("nan"), float("inf"), "abc", None])
def test_read_unusable_wavelength_raises(tmp_path, wavelength):
    """Regression (#1172): a Lambda that is not a positive finite number was read and applied as it stood"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", TTH_0=0.0, error_TTH_0=0.01, Lambda=wavelength)

    # Act / Assert
    with pytest.raises(ValueError, match="unusable wavelength") as error:
        calibration_file_io.read_calibration_json_file(calibration_file)
    assert calibration_file in str(error.value)
    assert repr(wavelength) in str(error.value)


@pytest.mark.parametrize("dropped", [("Lambda", "error_Lambda"), ("Lambda",)])
def test_read_missing_wavelength_raises(tmp_path, dropped):
    """Regression (#1172): a calibration without Lambda was read with a wavelength of 0, with or without its error"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", drop=dropped, TTH_0=0.0, error_TTH_0=0.01)

    # Act / Assert
    with pytest.raises(ValueError, match="no wavelength") as error:
        calibration_file_io.read_calibration_json_file(calibration_file)
    assert calibration_file in str(error.value)


def test_read_usable_wavelength_unchanged(tmp_path):
    """A normal calibration reads with the wavelength and error it was written with"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", TTH_0=0.0, error_TTH_0=0.01)

    # Act
    _, _, wavelength, wavelength_error, _ = calibration_file_io.read_calibration_json_file(calibration_file)

    # Assert
    assert wavelength == 1.54
    assert wavelength_error == 1e-4


def test_read_without_require_wavelength_reads_missing_as_zero(tmp_path):
    """require_wavelength=False keeps the earlier reading: no Lambda is 0 with an error of -1"""
    # Arrange
    calibration_file = _write_calibration(
        tmp_path / "cal.json", drop=("Lambda", "error_Lambda"), TTH_0=0.0, error_TTH_0=0.01
    )

    # Act
    _, _, wavelength, wavelength_error, _ = calibration_file_io.read_calibration_json_file(
        calibration_file, require_wavelength=False
    )

    # Assert
    assert wavelength == 0
    assert wavelength_error == -1


def test_read_wavelength_without_error_raises(tmp_path):
    """Unchanged by #1172: Lambda without error_Lambda is a missing wavelength parameter"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", drop=("error_Lambda",), TTH_0=0.0, error_TTH_0=0.01)

    # Act / Assert
    with pytest.raises(RuntimeError, match="Missing wave length related parameter"):
        calibration_file_io.read_calibration_json_file(calibration_file)


def test_read_missing_status_raises(tmp_path):
    """Unchanged by #1172: the other missing-key errors are still RuntimeErrors"""
    # Arrange
    calibration_file = _write_calibration(tmp_path / "cal.json", drop=("Status",), TTH_0=0.0, error_TTH_0=0.01)

    # Act / Assert
    with pytest.raises(RuntimeError, match="Missing status parameter"):
        calibration_file_io.read_calibration_json_file(calibration_file)


def test_read_missing_wavelength_and_status_raises_wavelength(tmp_path):
    """The wavelength is checked first: a file missing both reports the wavelength"""
    # Arrange
    calibration_file = _write_calibration(
        tmp_path / "cal.json", drop=("Lambda", "error_Lambda", "Status"), TTH_0=0.0, error_TTH_0=0.01
    )

    # Act / Assert
    with pytest.raises(ValueError, match="no wavelength"):
        calibration_file_io.read_calibration_json_file(calibration_file)


def test_from_dict_leaves_input_unchanged():
    """The caller's dictionary is not rewritten by the legacy two_theta_0 move or the missing-key fill"""
    # Arrange
    calibration = _calibration_dict(drop=("Shift_x", "error_Shift_x"), two_theta_0=0.2, error_two_theta_0=0.01)
    snapshot = copy.deepcopy(calibration)

    # Act
    shift, _, _, _, _ = calibration_file_io.calibration_from_dict(calibration, "cal.json")

    # Assert
    assert calibration == snapshot
    assert shift.two_theta_0 == pytest.approx(0.2)


def test_from_dict_unusable_wavelength_raises():
    """A dictionary with no file name is checked too, and the error still names the value"""
    # Arrange
    calibration = _calibration_dict(Lambda=-1.5)

    # Act / Assert
    with pytest.raises(ValueError, match=r"unusable wavelength \(Lambda = -1.5\)"):
        calibration_file_io.calibration_from_dict(calibration)


@pytest.mark.integration
def test_calibration_json_io():
    """Test the calibration file (in Json format) I/O methods

    Returns
    -------
    None
    """
    # Set test data
    gold_calib_file = "tests/data/HB2B_CAL_Si333.json"
    assert os.path.exists(gold_calib_file), "Test calibration file {} does not exist".format(gold_calib_file)

    # Import for future test
    with open(gold_calib_file, "r") as f:
        calib_dict = json.load(f)

    # Load to Shift object
    test_shifts, test_shifts_error, wl, wl_error, status = calibration_file_io.read_calibration_json_file(
        gold_calib_file
    )

    # Export again
    # use ordinal current time to avoid pre-existed test file
    now = datetime.datetime.now()
    test_calib_file = "test_calib_{}.json".format(now.toordinal())

    calibration_file_io.write_calibration_to_json(
        test_shifts, test_shifts_error, wl, wl_error, status, test_calib_file
    )
    assert os.path.exists(test_calib_file), "blabla"

    # Check file existing or not

    # Read again and test
    with open(test_calib_file, "r") as t:
        test_calib_dict = json.load(t)

    print(calib_dict)
    print(test_calib_dict)
    # compare
    if calib_dict == test_calib_dict:
        os.remove(test_calib_file)
    else:
        raise AssertionError("blabla")

    return


if __name__ == "__main__":
    pytest.main()
