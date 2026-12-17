"""Unit tests for pyrs.core.instrument_geometry.DENEXDetectorShift: values stored as float64 (#1052)"""

import json

import numpy as np
import pytest

from pyrs.core.instrument_geometry import DENEXDetectorGeometry, DENEXDetectorShift, HidraSetup
from pyrs.utilities.calibration_file_io import calibration_to_dict

FIELDS = ["center_shift_x", "center_shift_y", "center_shift_z", "rotation_x", "rotation_y", "rotation_z"]
FIELDS += ["two_theta_0"]


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float32(0.123456), float(np.float32(0.123456))),
        (np.float64(0.1), 0.1),
        (np.array([0.25]), 0.25),
        (2, 2.0),
        ("0.5", 0.5),
    ],
    ids=["float32", "float64", "one-element-array", "int", "string"],
)
@pytest.mark.filterwarnings("ignore:Conversion of an array with ndim > 0:DeprecationWarning")
def test_constructor_stores_python_floats(value, expected):
    # Act
    shift = DENEXDetectorShift(*[value] * 7)

    # Assert
    for field in FIELDS:
        stored = getattr(shift, field)
        assert type(stored) is float, field
        assert stored == expected, field


def test_error_above_360_degrees_constructs():
    """The class also holds errors, and a badly determined rotation's error may exceed 360 degrees"""
    # Act
    errors = DENEXDetectorShift(0.1, 0.1, 0.1, 400.0, 1e4, -2.0, 720.0)

    # Assert
    assert (errors.rotation_x, errors.rotation_y, errors.rotation_z, errors.two_theta_0) == (400.0, 1e4, -2.0, 720.0)


def test_constructor_non_number_raises():
    # Act / Assert
    with pytest.raises(TypeError, match="Rotation along X direction"):
        DENEXDetectorShift(0, 0, 0, "not a number", 0, 0, 0)


@pytest.mark.parametrize("field", ["rotation_x", "rotation_y", "rotation_z", "two_theta_0"])
def test_setter_still_rejects_angle_beyond_360(field):
    # Arrange
    shift = DENEXDetectorShift(0, 0, 0, 0, 0, 0, 0)

    # Act / Assert
    with pytest.raises(ValueError):
        setattr(shift, field, 400.0)


def test_set_from_dict_stores_python_floats():
    # Arrange
    shift = DENEXDetectorShift(0, 0, 0, 0, 0, 0, 0)

    # Act
    shift.set_from_dict({"shift x": np.float32(0.5), "rotation z": np.float32(1.5)})

    # Assert
    assert type(shift.center_shift_x) is float and shift.center_shift_x == 0.5
    assert type(shift.rotation_z) is float and shift.rotation_z == 1.5


def test_mask_record_defaults_to_not_recorded():
    # Arrange
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))

    # Act / Assert
    assert instrument.mask_record == {"source": "not recorded"}


def test_mask_record_without_source_key_raises():
    # Arrange
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))

    # Act / Assert
    with pytest.raises(ValueError, match="'source' key"):
        instrument.set_mask_record({"file": "HB2B_Mask.xml"})


def _calibration_with_status(status):
    shift = DENEXDetectorShift(0.001, -0.002, 0.003, 0.1, -0.2, 0.3, 0.0)
    error = DENEXDetectorShift(1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2, -1.0)
    return dict(calibration_to_dict(shift, error, 1.54, 1e-5, 1), Status=status)


def test_load_calibration_file_fractional_status_raises(tmp_path):
    """A calibration file whose status is 1.7 is refused, naming the file, never applied as status 1 (#1163 code
    review)"""
    # Arrange
    calibration_file = tmp_path / "HB2B_CAL_edited.json"
    calibration_file.write_text(json.dumps(_calibration_with_status(1.7)))
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_CAL_edited.json: calibration status must be a whole number, got 1.7"):
        instrument.load_calibration_file(str(calibration_file))


@pytest.mark.parametrize(
    "key, value",
    [("error_Rot_x", float("nan")), ("error_Shift_y", float("inf")), ("error_Lambda", float("nan"))],
    ids=["nan", "inf", "wavelength"],
)
def test_load_calibration_file_non_finite_error_is_unknown(tmp_path, key, value):
    """A NaN or infinite error in a calibration file (e.g. from a singular covariance) is taken as -2, unknown;
    the other errors are kept (#1163 review)"""
    # Arrange
    calibration = _calibration_with_status(1)
    calibration_file = tmp_path / "HB2B_CAL_singular.json"
    calibration_file.write_text(json.dumps(dict(calibration, **{key: value})))
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))

    # Act
    instrument.load_calibration_file(str(calibration_file))

    # Assert
    errors = dict(
        {f"error_{name}": error for name, error in instrument.geometry_shift_error.convert_to_dict().items()},
        error_Lambda=instrument.wavelength_error,
    )
    assert errors == {name: (-2.0 if name == key else calibration[name]) for name in errors}


def test_load_calibration_file_invalid_negative_error_raises(tmp_path):
    """A negative error other than -1 or -2 is refused, naming the file and the parameter (#1163 review)"""
    # Arrange
    calibration_file = tmp_path / "HB2B_CAL_edited.json"
    calibration_file.write_text(json.dumps(dict(_calibration_with_status(1), error_TTH_0=-0.5)))
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_CAL_edited.json: TTH_0 error must be >= 0"):
        instrument.load_calibration_file(str(calibration_file))


def test_set_calibration_record_workspace_missing_key_raises():
    """A stored workspace calibration without part of its shift is refused, naming the file and the keys (#1163
    review, ekapadi R4)"""
    # Arrange
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))
    record = {"source": "workspace", "calibration": {"Shift_x": 0.0, "Shift_y": 0.0, "Rot_x": 0.0}}

    # Act / Assert
    with pytest.raises(ValueError, match="run.h5: workspace calibration record lacks Shift_z, Rot_y, Rot_z, TTH_0"):
        instrument.set_calibration_record(record, where="run.h5")


def test_set_calibration_record_fractional_status_raises():
    """A project file's calibration record whose status is 1.7 is refused, naming the file (#1163 code review)"""
    # Arrange
    instrument = HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, 0.985, False))
    record = {"source": "file", "lambda_source": "file", "calibration": _calibration_with_status(1.7)}

    # Act / Assert
    with pytest.raises(ValueError, match="run.h5: .*calibration status must be a whole number, got 1.7"):
        instrument.set_calibration_record(record, where="run.h5")
