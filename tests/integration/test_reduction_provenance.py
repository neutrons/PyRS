"""Reduction records the calibration it applied in the project file it saves (#1053 part B)"""

import json

import h5py
import numpy as np
import pytest

from pyrs.calibration.provenance import file_record
from pyrs.core.calibration import AppliedCalibration, CalibrationSource, nominal_calibration
from pyrs.core.instrument_geometry import DENEXDetectorGeometry, DENEXDetectorShift, HidraSetup
from pyrs.core.monosetting import MonoSetting
from pyrs.core.nexus_conversion import NeXusConvertingApp
from pyrs.core.powder_pattern import ReductionApp
from pyrs.core.reduction_manager import HB2BReductionManager
from pyrs.core.workspaces import HidraWorkspace
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore
from pyrs.utilities.calibration_file_io import read_calibration_json_file, write_calibration_to_json

pytestmark = pytest.mark.integration

RUN = "tests/data/calibration_tests/HB2B_3510.nxs.h5"
MASK = "tests/data/HB2B_Mask_12-18-19.xml"
REFERENCE = "tests/data/calibration_tests/HB2B_3510_ring_reference.json"  # written before #1053: no provenance


def _reduce(
    tmp_path, calibration_file=None, workspace_shift=None, workspace_wavelength=None, name="reduced.h5", mask=MASK
):
    """Reduce sub-runs 1-2 and return the calibration record; the mask and binning record (#1068) is
    checked to be present and then left out, so each test compares only the calibration."""
    workspace = NeXusConvertingApp(RUN, mask).convert()
    if workspace_shift is not None:
        workspace.set_detector_shift(workspace_shift)
    if workspace_wavelength is not None:
        workspace.set_wavelength(workspace_wavelength, True)
    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reducer.reduce_data(
        sub_runs=[1, 2], instrument_file=None, calibration_file=calibration_file, mask=None, num_bins=256
    )
    path = tmp_path / name
    reducer.save_diffraction_data(str(path))
    project = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
    record = project.read_reduction_provenance()
    project.close()
    # a regression in recording must fail a test, not only warn (#1053 part B review)
    assert "error" not in record and record.get("source") != "unknown", record
    assert "error" not in record.pop("reduction", {"error": "no mask and binning record"})
    return record


RUN_GEOMETRY = {"detector_size": [1024, 1024], "pixel_dimension": [0.3 / 1024, 0.3 / 1024], "arm_length": 0.985}


def _calibration(calibration_file):
    """The calibration JSON's dictionary of a calibration file, as the project file must record it: its
    values, and the geometry within the calibration (here the run's: the test files carry none)."""
    from pyrs.utilities.calibration_file_io import calibration_to_dict

    return dict(calibration_to_dict(*read_calibration_json_file(calibration_file)), geometry=RUN_GEOMETRY)


def test_calibration_with_provenance_is_recorded(tmp_path):
    # Arrange - the reference calibration, written with a provenance block
    shift, error, wavelength, wavelength_error, status = read_calibration_json_file(REFERENCE)
    provenance = {"schema": 1, "method": "ring", "created": "2026-11-03T11:40:37-05:00", "steps": []}
    calibration = tmp_path / "with_provenance.json"
    write_calibration_to_json(
        shift, error, wavelength, wavelength_error, status, str(calibration), provenance=provenance
    )

    # Act
    record = _reduce(tmp_path, str(calibration))

    # Assert
    assert record["source"] == "file" and record["calibration_file"] == str(calibration)
    assert record["calibration"] == _calibration(str(calibration)) and record["calibration"]["Status"] == status
    assert record["created"] == "2026-11-03T11:40:37-05:00"
    assert record["created_source"] == "calibration provenance"
    assert record["provenance"] == provenance


def test_old_calibration_uses_its_labelled_modification_time(tmp_path):
    # Act
    record = _reduce(tmp_path, REFERENCE)

    # Assert - no provenance in the file: the time is the file's modification time, and says so
    assert record["source"] == "file" and "provenance" not in record
    assert record["created_source"] == "file modification time"
    assert record["calibration"] == _calibration(REFERENCE)


def test_workspace_shift_is_recorded_without_invented_errors(tmp_path):
    # Arrange
    shift = DENEXDetectorShift(0.001, -0.002, 0.003, 0.1, -0.2, 0.3, 0.25)

    # Act
    record = _reduce(tmp_path, workspace_shift=shift)

    # Assert - the nominal (mono) wavelength is not recorded as applied
    assert record["source"] == "workspace"
    shift = {
        k: record["calibration"][k] for k in ("Shift_x", "Shift_y", "Shift_z", "Rot_x", "Rot_y", "Rot_z", "TTH_0")
    }
    assert list(shift.values()) == [0.001, -0.002, 0.003, 0.1, -0.2, 0.3, 0.25]
    assert record["calibration"]["Lambda"] is None  # the nominal (mono) wavelength is not recorded as applied
    assert record["lambda_source"] == "workspace has no calibrated wavelength: not recorded"
    assert "Status" not in record["calibration"] and "provenance" not in record


def test_workspace_calibrated_wavelength_is_recorded(tmp_path):
    # Arrange
    shift = DENEXDetectorShift(0.001, -0.002, 0.003, 0.1, -0.2, 0.3, 0.25)

    # Act
    record = _reduce(tmp_path, workspace_shift=shift, workspace_wavelength=1.5306)

    # Assert
    assert record["calibration"]["Lambda"] == 1.5306 and record["lambda_source"] == "workspace calibrated wavelength"
    assert record["calibration"]["geometry"] == RUN_GEOMETRY and record["geometry_source"] == "run"


def test_no_calibration_is_recorded_as_none(tmp_path):
    # Arrange - the nominal calibration of the run's monochromator, at the run's distance (#1141)
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    mono = MonoSetting.getFromRotation(float(workspace.get_sample_log_value("mrot", 1)))
    nominal = nominal_calibration(mono, l2=workspace.get_instrument_setup().arm_length)

    # Act
    record = _reduce(tmp_path)

    # Assert
    assert record == {"source": "none", "calibration_hash": nominal.content_hash}


def test_recorded_calibration_rebuilds_the_instrument(tmp_path):
    """The point of the instrument object: re-reduce with exactly the calibration that was applied"""
    # Arrange
    record = _reduce(tmp_path, REFERENCE)
    project = HidraProjectFile(str(tmp_path / "reduced.h5"), HidraProjectFileMode.READONLY)
    geometry = NeXusConvertingApp(RUN, MASK).convert().get_instrument_setup()

    # Act
    instrument = project.read_reduction_instrument(geometry)

    # Assert
    shift, error, wavelength, _, status = read_calibration_json_file(REFERENCE)
    assert instrument.geometry_shift.convert_to_dict() == shift.convert_to_dict()
    assert instrument.geometry_shift_error.convert_error_to_dict() == error.convert_error_to_dict()
    assert instrument.get_wavelength(None) == wavelength and instrument.calibration_status == status
    assert record["calibration"] == instrument.calibration_dict()
    json.dumps(record)


def _reduction_record(path):
    project = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
    record = project.read_reduction_provenance()["reduction"]
    project.close()
    return record


def test_mask_file_and_settings_are_recorded(tmp_path):
    """#1068: the mask file named in the record is the one applied, with its SHA-256; the settings as asked"""
    # Act
    _reduce(tmp_path)
    record = _reduction_record(tmp_path / "reduced.h5")

    # Assert
    assert record["mask"] == dict(file_record(MASK), source="file")
    assert record["settings"] == {
        "num_bins": 256,
        "min_2theta": None,
        "max_2theta": None,
        "delta_2theta": None,
        "eta_step": None,
        "eta_min": -8.2,
        "eta_max": 8.2,
        "mask_id": None,
        "extra_mask": None,
    }


def test_no_mask_file_is_recorded_as_none(tmp_path):
    # Act
    _reduce(tmp_path, mask=None)

    # Assert
    assert _reduction_record(tmp_path / "reduced.h5")["mask"] == {"source": "none"}


def test_reloaded_project_file_keeps_its_mask_source(tmp_path):
    """A saved project file loads with the mask it was reduced with, not "not recorded" """
    # Arrange
    _reduce(tmp_path)
    workspace = HidraWorkspace()
    project = HidraProjectFile(str(tmp_path / "reduced.h5"), HidraProjectFileMode.READONLY)

    # Act
    workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=False)
    project.close()

    # Assert
    assert workspace.get_detector_mask_source() == dict(file_record(MASK), source="file")


def test_older_project_file_mask_source_is_not_recorded():
    """A file reduced before #1068 loads, its mask source unknown"""
    # Arrange
    workspace = HidraWorkspace()
    project = HidraProjectFile("tests/data/HB2B_1327.h5", HidraProjectFileMode.READONLY)

    # Act
    workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=True)
    project.close()

    # Assert
    assert workspace.get_detector_mask_source() == {"source": "not recorded"}


def test_appended_reduction_replaces_the_record(tmp_path):
    """A reduction saved into an existing file (append_mode) replaces its record: one record, the newest"""
    # Arrange
    path = tmp_path / "reduced.h5"
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    for num_bins in (256, 128):
        reducer = ReductionApp()
        reducer.load_hidra_workspace(workspace)

        # Act - the second pass is saved into the first one's file
        reducer.reduce_data(sub_runs=[1], instrument_file=None, calibration_file=None, mask=None, num_bins=num_bins)
        reducer.save_diffraction_data(str(path), append_mode=path.exists())

    # Assert - the mask is kept, the binning is the newest
    record = _reduction_record(path)
    assert record["mask"] == dict(file_record(MASK), source="file") and record["settings"]["num_bins"] == 128


def _reducer(calibration_file=None):
    """Sub-runs 1-2 of the run reduced (not saved): the reducer, and the workspace carrying what it applied."""
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reducer.reduce_data(
        sub_runs=[1, 2], instrument_file=None, calibration_file=calibration_file, mask=None, num_bins=256
    )
    return reducer, workspace


def _reduced_workspace(calibration_file=None):
    return _reducer(calibration_file)[1]


def _run_l2(workspace):
    """The distance the reduction used: HB2B_3510 has no L2 log, so the instrument's arm length."""
    assert workspace.get_l2(1) is None
    return workspace.get_instrument_setup().arm_length


def test_reduction_records_file_calibration():
    """Reduction sets the applied calibration on the workspace: the file's, at the distance it used (#1141)"""
    # Arrange
    shift, error, wavelength, wavelength_error, status = read_calibration_json_file(REFERENCE)

    # Act
    workspace = _reduced_workspace(REFERENCE)

    # Assert
    applied = workspace.get_applied_calibration()
    assert applied.source is CalibrationSource.FILE and applied.status == int(status)
    assert applied.shift.convert_to_dict() == shift.convert_to_dict()
    assert applied.shift_error.convert_to_dict() == error.convert_to_dict()
    assert (applied.wavelength, applied.wavelength_error) == (float(wavelength), float(wavelength_error))
    assert applied.l2 == _run_l2(workspace)


def test_reduction_without_file_records_nominal():
    """No calibration file: the nominal calibration of the run's monochromator, from its mrot log (#1141)"""
    # Act
    workspace = _reduced_workspace()

    # Assert
    mono = MonoSetting.getFromRotation(float(workspace.get_sample_log_value("mrot", 1)))
    applied = workspace.get_applied_calibration()
    assert applied.source is CalibrationSource.NONE
    assert applied.same_calibration_as(nominal_calibration(mono, l2=_run_l2(workspace)))


def _saved(tmp_path, name, calibration_file=None):
    """Sub-runs 1-2 reduced and saved; returns the project file's path and the reduced workspace."""
    reducer, workspace = _reducer(calibration_file)
    path = tmp_path / name
    reducer.save_diffraction_data(str(path))
    return path, workspace


def _loaded(path):
    workspace = HidraWorkspace("loaded")
    project = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
    workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=True)
    project.close()
    return workspace


@pytest.mark.parametrize("calibration_file", [REFERENCE, None], ids=["file", "nominal"])
def test_saved_calibration_reloads(tmp_path, calibration_file):
    """A saved reduction loads back carrying the calibration it was reduced with (#1141)"""
    # Arrange
    path, reduced = _saved(tmp_path, "reduced.h5", calibration_file)

    # Act
    loaded = _loaded(path)

    # Assert
    assert loaded.get_applied_calibration().to_dict() == reduced.get_applied_calibration().to_dict()


@pytest.mark.parametrize(
    "first, appended, kept",
    [(REFERENCE, REFERENCE, True), (REFERENCE, None, False), (None, REFERENCE, False)],
    ids=["same", "other", "first-has-none"],
)
def test_append_keeps_only_a_shared_calibration(tmp_path, first, appended, kept):
    """Combined data carry a calibration only if every file carries the same one (#1141); a file without a
    record (here reduced without a calibration file before #1141) breaks it whichever comes first"""
    # Arrange
    paths = []
    for name, calibration_file in (("first.h5", first), ("appended.h5", appended)):
        path, _ = _saved(tmp_path, name, calibration_file)
        if calibration_file is None:
            _as_written_before_1141(path)
        paths.append(path)
    combined = _loaded(paths[0])
    expected = combined.get_applied_calibration() if combined.has_applied_calibration() else None

    # Act
    project = HidraProjectFile(str(paths[1]), HidraProjectFileMode.READONLY)
    combined.append_hidra_project(project)
    project.close()

    # Assert
    assert combined.has_applied_calibration() is kept
    if kept:
        assert combined.get_applied_calibration().to_dict() == expected.to_dict()


def _shifted_reference(tmp_path):
    """REFERENCE with Shift_x moved by 0.1 mm: another known calibration."""
    shift, error, wavelength, wavelength_error, status = read_calibration_json_file(REFERENCE)
    shift.center_shift_x += 1e-4
    path = tmp_path / "HB2B_CAL_shifted.json"
    write_calibration_to_json(shift, error, wavelength, wavelength_error, status, str(path))
    return str(path)


def test_append_of_another_known_calibration_is_refused(tmp_path):
    """Two files with different known calibrations combine for viewing, but the combined data carry none, and the
    refusal names the file that broke it rather than saying "reduce again" (#1163 review, ekapadi D7 and D10)"""
    # Arrange
    first, _ = _saved(tmp_path, "first.h5", REFERENCE)
    appended, _ = _saved(tmp_path, "appended.h5", _shifted_reference(tmp_path))
    combined = _loaded(first)

    # Act
    project = HidraProjectFile(str(appended), HidraProjectFileMode.READONLY)
    combined.append_hidra_project(project)
    project.close()

    # Assert
    assert not combined.has_applied_calibration()
    assert combined.calibration_mismatches == [f"{appended} carries another calibration than the data before it"]
    with pytest.raises(RuntimeError, match="combines files whose calibrations differ"):
        combined.get_applied_calibration()


def _write_geometry(path, arm_length):
    """Store an instrument geometry in a project file, as converted files carry one."""
    project = HidraProjectFile(str(path), HidraProjectFileMode.READWRITE)
    project.write_instrument_geometry(
        HidraSetup(DENEXDetectorGeometry(1024, 1024, 0.3 / 1024, 0.3 / 1024, arm_length, False))
    )
    project.close()


@pytest.mark.parametrize(
    "stated_by, appended_l2, kept",
    [("record", 0.99, False), ("record", 0.985, True), ("geometry", 0.99, False), ("geometry", 0.985, True)],
    ids=["record-other-distance", "record-same-distance", "geometry-other-distance", "geometry-same-distance"],
)
def test_appended_older_file_keeps_its_own_distance(tmp_path, stated_by, appended_l2, kept):
    """An appended file reduced between #1053 and #1141 is rebuilt at the distance it states (its record's run
    geometry, or its own geometry), never at the first file's: the same calibration at another distance is another
    calibration (#1141 review)"""
    # Arrange - both reduced with REFERENCE, without L2 logs; the first file stores a 0.985 m geometry
    paths = []
    for name in ("first.h5", "appended.h5"):
        path, _ = _saved(tmp_path, name, REFERENCE)
        _as_written_before_1141(path)
        paths.append(path)
    _write_geometry(paths[0], 0.985)
    if stated_by == "record":
        with h5py.File(paths[1], "a") as h5:
            h5["instrument/calibration"].attrs["calibration_run_geometry"] = json.dumps(
                dict(RUN_GEOMETRY, arm_length=appended_l2)
            )
    else:
        _write_geometry(paths[1], appended_l2)
    combined = _loaded(paths[0])
    assert combined.get_applied_calibration().l2 == 0.985
    assert _loaded(paths[1]).get_applied_calibration().l2 == appended_l2

    # Act
    project = HidraProjectFile(str(paths[1]), HidraProjectFileMode.READONLY)
    combined.append_hidra_project(project)
    project.close()

    # Assert
    assert combined.has_applied_calibration() is kept
    reasons = [] if kept else [f"{paths[1]} carries another calibration than the data before it"]
    assert combined.calibration_mismatches == reasons


def test_older_project_file_loads_without_record():
    """A project file reduced before #1053 still loads; it just carries no applied calibration"""
    # Act
    loaded = _loaded("tests/data/HB2B_1327.h5")

    # Assert
    assert not loaded.has_applied_calibration()


def _as_written_before_1141(path):
    """Remove the stored record and its hash, as a file reduced between #1053 and #1141 has them."""
    with h5py.File(path, "a") as h5:
        group = h5["instrument/calibration"]
        del group["applied_calibration_json"]
        del group.attrs["calibration_hash"]


def test_older_file_record_is_rebuilt(tmp_path):
    """A file reduced with a calibration file between #1053 and #1141 gets the same record back (option A): its
    distance from the geometry its record states, as HB2B_3510 has no L2 log and the file no geometry"""
    # Arrange
    path, reduced = _saved(tmp_path, "reduced.h5", REFERENCE)
    _as_written_before_1141(path)

    # Act
    loaded = _loaded(path)

    # Assert
    assert loaded.get_applied_calibration().same_calibration_as(reduced.get_applied_calibration())


@pytest.mark.parametrize("raised", [KeyError, IndexError, TypeError])
def test_rebuild_defect_is_not_hidden(tmp_path, monkeypatch, raised):
    """Only a record the rebuild refuses loads without a calibration: any other error in the rebuild is a defect
    in the code, raised rather than reported as "no calibration" (#1163 review, R5)"""
    # Arrange
    path, _ = _saved(tmp_path, "reduced.h5", REFERENCE)
    _as_written_before_1141(path)

    def fail(*args, **kwargs):
        raise raised("a defect in the rebuild")

    monkeypatch.setattr(AppliedCalibration, "from_reduction_record", fail)

    # Act / Assert
    with pytest.raises(raised, match="a defect in the rebuild"):
        _loaded(path)


def test_older_none_record_is_not_rebuilt(tmp_path):
    """Reduced without a calibration file before #1141: no record, so it is refused where one is needed"""
    # Arrange
    path, _ = _saved(tmp_path, "reduced.h5")
    _as_written_before_1141(path)

    # Act
    loaded = _loaded(path)

    # Assert
    assert not loaded.has_applied_calibration()


def test_unstatable_calibration_stops_before_reducing(tmp_path, monkeypatch):
    """A calibration whose record cannot be built stops the reduction before it reduces anything or records a
    calibration (#1141 review). With an earlier reduction in the workspace, see
    test_refused_calibration_clears_only_the_record."""
    # Arrange - an error that is neither >= 0 nor a -1/-2 code
    shift, error, wavelength, wavelength_error, status = read_calibration_json_file(REFERENCE)
    error.center_shift_x = -0.5
    calibration = tmp_path / "HB2B_CAL_bad.json"
    write_calibration_to_json(shift, error, wavelength, wavelength_error, status, str(calibration))
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reduced = []
    monkeypatch.setattr(
        reducer._reduction_manager, "reduce_diffraction_data", lambda *args, **kwargs: reduced.append(True)
    )

    # Act / Assert
    with pytest.raises(ValueError, match="HB2B_CAL_bad.json: Shift_x error must be"):
        reducer.reduce_data(
            sub_runs=[1, 2], instrument_file=None, calibration_file=str(calibration), mask=None, num_bins=256
        )
    assert not reduced and not workspace.has_applied_calibration()


@pytest.mark.parametrize("value", [None, 10**400], ids=["null", "too-large"])
def test_unreadable_older_record_still_loads(tmp_path, value):
    """An older record with a null value, or a number too large for a float, cannot be rebuilt, but the file still
    loads, without a record"""
    # Arrange - a #1053-era record whose calibration holds such an error (`jsonable` writes NaN as null)
    path, _ = _saved(tmp_path, "reduced.h5", REFERENCE)
    _as_written_before_1141(path)
    with h5py.File(path, "a") as h5:
        group = h5["instrument/calibration"]
        stored = json.loads(group["calibration_json"][()])
        stored["error_Shift_x"] = value
        del group["calibration_json"]
        group.create_dataset("calibration_json", data=json.dumps(stored))

    # Act
    loaded = _loaded(path)

    # Assert
    assert not loaded.has_applied_calibration()


def test_tampered_stored_record_is_not_rebuilt(tmp_path):
    """A stored record that fails its hash check is corrupt: no record, never one rebuilt from the descriptive
    record beside it (#1141)"""
    # Arrange
    path, _ = _saved(tmp_path, "reduced.h5", REFERENCE)
    with h5py.File(path, "a") as h5:
        group = h5["instrument/calibration"]
        stored = json.loads(group["applied_calibration_json"][()])
        stored["l2"] = 0.9
        del group["applied_calibration_json"]
        group.create_dataset("applied_calibration_json", data=json.dumps(stored))

    # Act
    loaded = _loaded(path)

    # Assert
    assert not loaded.has_applied_calibration()


def test_unrecordable_calibration_fails_the_save(tmp_path, monkeypatch):
    """A reduction whose calibration record cannot be built is not saved, and no file is written (#1141)"""
    # Arrange
    reducer, _ = _reducer(REFERENCE)

    def broken():
        raise AttributeError("no shift")

    monkeypatch.setattr(reducer._instrument, "calibration_record", broken)
    path = tmp_path / "reduced.h5"

    # Act / Assert
    with pytest.raises(RuntimeError, match="could not be recorded, so nothing is saved"):
        reducer.save_diffraction_data(str(path))
    assert not path.exists()


def test_differing_l2_stops_before_reducing(monkeypatch):
    """Sub-runs at different distances are refused by reduce_data itself, before the workspace changes (#1141)"""
    # Arrange
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    sub_runs = np.asarray(workspace.get_sub_runs())
    workspace.set_sample_log("L2", sub_runs, np.where(sub_runs == 1, 0.95, 0.96))
    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reduced = []
    monkeypatch.setattr(
        reducer._reduction_manager, "reduce_diffraction_data", lambda *args, **kwargs: reduced.append(True)
    )

    # Act / Assert
    with pytest.raises(RuntimeError, match=r"L2\) differs"):
        reducer.reduce_data(sub_runs=[1, 2], instrument_file=None, calibration_file=None, mask=None, num_bins=256)
    assert not reduced and not workspace.has_applied_calibration()


def test_refused_calibration_clears_only_the_record(tmp_path):
    """A calibration that cannot be applied leaves the earlier reduction's wavelength and data unchanged, and no
    calibration record: a failed reduction never keeps the earlier one (#1163 review, D2 and D8)"""
    # Arrange - reduced with REFERENCE, then a file with another wavelength and an invalid error
    reducer, workspace = _reducer(REFERENCE)
    wavelength_before = workspace.get_wavelength(True, True)
    # copies: the reducer may hand back views of the workspace's arrays
    data_before = {
        sub_run: [np.array(a, copy=True) for a in reducer.get_diffraction_data(sub_run)] for sub_run in (1, 2)
    }
    shift, error, wavelength, wavelength_error, status = read_calibration_json_file(REFERENCE)
    error.center_shift_x = -0.5
    calibration = tmp_path / "HB2B_CAL_bad.json"
    write_calibration_to_json(shift, error, float(wavelength) + 0.1, wavelength_error, status, str(calibration))

    # Act
    with pytest.raises(ValueError, match="HB2B_CAL_bad.json: Shift_x error must be"):
        reducer.reduce_data(
            sub_runs=[1, 2], instrument_file=None, calibration_file=str(calibration), mask=None, num_bins=256
        )

    # Assert
    assert not workspace.has_applied_calibration()
    assert workspace.get_wavelength(True, True) == wavelength_before
    for sub_run, arrays in data_before.items():
        for got, expected in zip(reducer.get_diffraction_data(sub_run), arrays):
            np.testing.assert_array_equal(got, expected)


def test_failed_reduction_cannot_be_saved(tmp_path, monkeypatch):
    """A re-reduction that fails before it reduces anything still leaves no calibration record, so a save is
    refused and writes nothing: neither the earlier reduction nor a mix with the failed one (#1163 review, D2)"""
    # Arrange - sub-runs 1-2 reduced with REFERENCE; sub-run 3 then fails loading its vanadium
    reducer, _ = _reducer(REFERENCE)

    def vanadium_fails(*args, **kwargs):
        raise OSError("injected failure: vanadium")

    monkeypatch.setattr(reducer._reduction_manager, "load_vanadium", vanadium_fails)
    with pytest.raises(OSError, match="injected failure: vanadium"):
        reducer.reduce_data(
            sub_runs=[3], instrument_file=None, calibration_file=None, van_file="van.h5", mask=None, num_bins=256
        )
    path = tmp_path / "reduced.h5"

    # Act / Assert
    with pytest.raises(RuntimeError, match="no applied calibration"):
        reducer.save_diffraction_data(str(path))
    assert not path.exists()


def test_failed_close_keeps_the_save_error(tmp_path, monkeypatch):
    """When closing the file after a failed save also fails, the save's own error is raised (#1163 code review)"""
    # Arrange
    reducer, _ = _reducer()
    monkeypatch.setattr(*_failing("record"))
    close = HidraProjectFile.close
    failed = []

    def close_fails(self):  # once: the file's own __del__ closes it again
        close(self)
        if not failed:
            failed.append(True)
            raise OSError("close failed")

    monkeypatch.setattr(HidraProjectFile, "close", close_fails)

    # Act / Assert
    with pytest.raises(OSError, match="injected failure: record"):
        reducer.save_diffraction_data(str(tmp_path / "reduced.h5"))


def test_failed_rereduction_leaves_no_record(monkeypatch):
    """A re-reduction that fails part-way leaves its data with no calibration record, never the earlier one
    (#1141 review)"""
    # Arrange - sub-run 1 is reduced again, then sub-run 2 fails
    reducer, workspace = _reducer(REFERENCE)
    reduce_sub_run = reducer._reduction_manager.reduce_sub_run_diffraction

    def fails_on_sub_run_2(workspace, sub_run, *args, **kwargs):
        if sub_run == 2:
            raise RuntimeError("sub-run 2 failed")
        return reduce_sub_run(workspace, sub_run, *args, **kwargs)

    monkeypatch.setattr(reducer._reduction_manager, "reduce_sub_run_diffraction", fails_on_sub_run_2)

    # Act
    with pytest.raises(RuntimeError, match="sub-run 2 failed"):
        reducer.reduce_data(sub_runs=[1, 2], instrument_file=None, calibration_file=None, mask=None, num_bins=256)

    # Assert
    assert not workspace.has_applied_calibration()


def _failing(step):
    """A patch target and replacement that make one write of a save fail: "nothing" before anything is written,
    "data" once the reduced data are written, "wavelength" and "record" at those writes, "after-record" once the
    record is written (as a record write failing part-way would leave it)."""

    def raises(*args, **kwargs):
        raise OSError(f"injected failure: {step}")

    def then_raises(original):
        def writes_then_raises(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raises()

        return writes_then_raises

    return {
        "nothing": (HidraProjectFile, "write_reduced_diffraction_data_set", raises),
        "data": (
            HidraProjectFile,
            "write_reduced_diffraction_data_set",
            then_raises(HidraProjectFile.write_reduced_diffraction_data_set),
        ),
        "wavelength": (HidraWorkspace, "save_wavelength", raises),
        "record": (HidraProjectFile, "write_reduction_provenance", raises),
        "after-record": (
            HidraProjectFile,
            "write_reduction_provenance",
            then_raises(HidraProjectFile.write_reduction_provenance),
        ),
    }[step]


@pytest.mark.parametrize("step", ["nothing", "data", "wavelength", "record", "after-record"])
@pytest.mark.parametrize("into_existing", [False, True], ids=["new-file", "append"])
def test_failed_save_leaves_no_record(tmp_path, monkeypatch, step, into_existing):
    """A save that fails at any write leaves no calibration record: never the new one beside old or partly written
    data, nor the old one beside data the save may have changed. A file already holding a reduction loses its record
    even when the failure comes before anything is written (#1141 review: deliberately conservative). In a new file
    the record is written last, so only "after-record" needs the cleanup there; the other new-file cases pin the
    order of the writes."""
    # Arrange
    path = tmp_path / "reduced.h5"
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    if into_existing:
        reducer = ReductionApp()
        reducer.load_hidra_workspace(workspace)
        reducer.reduce_data(sub_runs=[1], instrument_file=None, calibration_file=REFERENCE, mask=None, num_bins=256)
        reducer.save_diffraction_data(str(path))
        existing = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
        assert existing.read_applied_calibration().source is CalibrationSource.FILE  # what the save must remove
        existing.close()
    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reducer.reduce_data(sub_runs=[1], instrument_file=None, calibration_file=None, mask=None, num_bins=256)
    monkeypatch.setattr(*_failing(step))

    # Act
    with pytest.raises(OSError, match=f"injected failure: {step}"):
        reducer.save_diffraction_data(str(path), append_mode=into_existing)

    # Assert
    project = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
    try:
        with pytest.raises(RuntimeError, match="no applied calibration record"):
            project.read_applied_calibration()
        record = project.read_reduction_provenance()
        assert "source" not in record and "reduction" not in record
    finally:
        project.close()


def test_failed_cleanup_keeps_the_save_error(tmp_path, monkeypatch):
    """When removing the record after a failed save also fails, the save's own error is raised (#1163 review)"""
    # Arrange
    reducer, _ = _reducer()
    monkeypatch.setattr(*_failing("record"))

    def cleanup_fails(self):
        raise ValueError("cleanup failed")

    monkeypatch.setattr(HidraProjectFile, "clear_reduction_provenance", cleanup_fails)

    # Act / Assert
    with pytest.raises(OSError, match="injected failure: record"):
        reducer.save_diffraction_data(str(tmp_path / "reduced.h5"))


def _converted_with_repeated_arm_angle():
    """HB2B_3510 with sub-run 3's arm angle set to sub-run 2's, as a strain scan at a fixed arm has."""
    workspace = NeXusConvertingApp(RUN, MASK).convert()
    sub_runs = np.asarray(workspace.get_sub_runs())
    two_theta = np.array([workspace.get_detector_2theta(sub_run) for sub_run in sub_runs])
    two_theta[sub_runs == 3] = two_theta[sub_runs == 2]
    workspace.set_sample_log("2theta", sub_runs, two_theta)
    return workspace


def test_reused_reducer_rebuilds_its_engine():
    """A ReductionApp reducing again applies the new calibration: never the engine an earlier reduction built
    with another calibration at the same arm angle (#1163 review, ekapadi D3)"""
    # Arrange - reduced with REFERENCE, then sub-run 3 (at sub-run 2's arm angle) without a calibration file
    reused = ReductionApp()
    reused.load_hidra_workspace(_converted_with_repeated_arm_angle())
    reused.reduce_data(sub_runs=[1, 2], instrument_file=None, calibration_file=REFERENCE, mask=None, num_bins=256)
    fresh = ReductionApp()
    fresh.load_hidra_workspace(_converted_with_repeated_arm_angle())

    # Act
    for reducer in (reused, fresh):
        reducer.reduce_data(sub_runs=[3], instrument_file=None, calibration_file=None, mask=None, num_bins=256)

    # Assert
    for got, expected in zip(reused.get_diffraction_data(sub_run=3), fresh.get_diffraction_data(sub_run=3)):
        np.testing.assert_array_equal(got, expected)
    # guard: REFERENCE must reduce sub-run 3 differently from nominal, or the check above tests nothing
    with_reference = ReductionApp()
    with_reference.load_hidra_workspace(_converted_with_repeated_arm_angle())
    with_reference.reduce_data(sub_runs=[3], instrument_file=None, calibration_file=REFERENCE, mask=None, num_bins=256)
    assert not np.array_equal(
        with_reference.get_diffraction_data(sub_run=3)[1], fresh.get_diffraction_data(sub_run=3)[1]
    )


def test_non_text_stored_record_still_loads(tmp_path):
    """A stored record that is not text is corrupt: the file loads without a record rather than failing to load
    (#1163 review, ekapadi R5)"""
    # Arrange
    path, _ = _saved(tmp_path, "reduced.h5", REFERENCE)
    with h5py.File(path, "a") as h5:
        group = h5["instrument/calibration"]
        del group["applied_calibration_json"]
        group.create_dataset("applied_calibration_json", data=np.arange(3))

    # Act
    loaded = _loaded(path)

    # Assert
    assert not loaded.has_applied_calibration()


def test_older_non_text_calibration_still_loads(tmp_path):
    """An older file (no stored applied record) whose calibration record is not text: the file loads without a
    calibration rather than failing to load (#1163 review, as R5 for the applied record)"""
    # Arrange
    path, _ = _saved(tmp_path, "reduced.h5", REFERENCE)
    _as_written_before_1141(path)
    with h5py.File(path, "a") as h5:
        group = h5["instrument/calibration"]
        del group["calibration_json"]
        group.create_dataset("calibration_json", data=np.arange(3))

    # Act
    loaded = _loaded(path)

    # Assert
    assert not loaded.has_applied_calibration()


def test_rereduction_without_file_saves_nominal_wavelength(tmp_path):
    """Reduced with a calibration file, then again without one: the file saves the nominal wavelength its record
    states, never the earlier file's calibrated one (#1163 review)"""
    # Arrange
    reducer, _ = _reducer(REFERENCE)

    # Act
    reducer.reduce_data(sub_runs=[1, 2], instrument_file=None, calibration_file=None, mask=None, num_bins=256)
    path = tmp_path / "rereduced.h5"
    reducer.save_diffraction_data(str(path))

    # Assert
    project = HidraProjectFile(str(path), HidraProjectFileMode.READONLY)
    saved, recorded = project.read_wavelengths(), project.read_applied_calibration()
    project.close()
    assert recorded.source is CalibrationSource.NONE
    assert float(saved) == recorded.wavelength
    # guard: REFERENCE's wavelength is not the nominal one, or the check above tests nothing
    assert float(read_calibration_json_file(REFERENCE)[2]) != recorded.wavelength


def test_wavelength_unlike_the_record_fails_the_save(tmp_path):
    """A workspace wavelength changed after its reduction contradicts the record: the save writes nothing"""
    # Arrange
    reducer, workspace = _reducer()
    workspace.set_wavelength(1.6, False)
    path = tmp_path / "contradicting.h5"

    # Act / Assert
    with pytest.raises(RuntimeError, match="wavelength 1.6 A differs"):
        reducer.save_diffraction_data(str(path))
    assert not path.exists()


def test_save_after_another_reducer_raises(tmp_path):
    """Two reducers on one workspace: the first cannot save data and a record the second produced, beside its
    own sub-runs, vanadium and settings (#1163 review)"""
    # Arrange
    first, workspace = _reducer()
    second = ReductionApp()
    second.load_hidra_workspace(workspace)
    second.reduce_data(sub_runs=[1], instrument_file=None, calibration_file=REFERENCE, mask=None, num_bins=256)
    path = tmp_path / "mixed.h5"

    # Act / Assert
    with pytest.raises(RuntimeError, match="this reducer did not produce"):
        first.save_diffraction_data(str(path))
    assert not path.exists()
    second.save_diffraction_data(str(tmp_path / "second.h5"))  # the reducer that produced them still can


def test_manager_rereduction_clears_the_record():
    """Reducing again through HB2BReductionManager directly resets the data, and with them their record: it no
    longer describes them (#1163 review)"""
    # Arrange
    _, workspace = _reducer(REFERENCE)
    manager = HB2BReductionManager()
    manager.init_session("direct", workspace)

    # Act
    manager.reduce_diffraction_data(
        "direct", apply_calibrated_geometry=False, num_bins=256, sub_run_list=[1, 2], mask=None, mask_id=None
    )

    # Assert
    assert not workspace.has_applied_calibration()


@pytest.mark.parametrize("step", ["_append_sample_logs", "_appended_calibration"])
def test_failed_append_leaves_no_record(tmp_path, monkeypatch, step):
    """A combine that fails after appending data, logs included, or while reading the appended file's
    calibration, leaves the combined data with no record, never the first file's (#1163 review)"""
    # Arrange - two files with the same calibration, so a successful append would keep it
    paths = [_saved(tmp_path, name, REFERENCE)[0] for name in ("first.h5", "appended.h5")]
    combined = _loaded(paths[0])
    assert combined.has_applied_calibration()

    def fail(*args, **kwargs):
        raise KeyError(f"{step} failed")

    monkeypatch.setattr(HidraWorkspace, step, fail)
    project = HidraProjectFile(str(paths[1]), HidraProjectFileMode.READONLY)

    # Act
    with pytest.raises(KeyError, match=f"{step} failed"):
        combined.append_hidra_project(project)
    project.close()

    # Assert
    assert not combined.has_applied_calibration()


def test_failed_reload_leaves_no_record(tmp_path, monkeypatch):
    """A workspace loading a second file that fails part-way keeps no record of the first (#1163 review)"""
    # Arrange
    first, second = (_saved(tmp_path, name, REFERENCE)[0] for name in ("first.h5", "second.h5"))
    workspace = _loaded(first)
    assert workspace.has_applied_calibration()

    def fail(*args, **kwargs):
        raise KeyError("sample logs failed")

    monkeypatch.setattr(HidraWorkspace, "_load_sample_logs", fail)
    project = HidraProjectFile(str(second), HidraProjectFileMode.READONLY)

    # Act
    with pytest.raises(KeyError, match="sample logs failed"):
        workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=True)
    project.close()

    # Assert
    assert not workspace.has_applied_calibration()
