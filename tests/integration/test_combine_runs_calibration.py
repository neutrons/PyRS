"""Combine runs checks the calibrations of the project files it merges (#1063)"""

import shutil

import pytest

from pyrs.core.calibration import UNKNOWN_ERROR, AppliedCalibration, CalibrationSource
from pyrs.core.calibration_parameters import SHIFT_PARAMETERS
from pyrs.core.monosetting import MonoSetting
from pyrs.interface.combine_runs.combine_runs_model import CombineRunsModel
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore
from pyrs.projectfile.file_object import CalibrationMismatchError, ReductionMismatchError

pytestmark = pytest.mark.integration

FILES = ["tests/data/HB2B_1327.h5", "tests/data/HB2B_1328.h5"]  # historic: reduced before #1053
CALIBRATION = {
    "Shift_x": 0.001,
    "Shift_y": -0.002,
    "Shift_z": 0.003,
    "Rot_x": 0.1,
    "Rot_y": -0.2,
    "Rot_z": 0.3,
    "TTH_0": 0.25,
    "Lambda": 1.5306,
    "Status": 1.0,
    "geometry": {"detector_size": [1024, 1024], "pixel_dimension": [0.3 / 1024, 0.3 / 1024], "arm_length": 0.985},
}
REDUCTION = {"mask": {"source": "none"}, "settings": {"num_bins": 720, "eta_step": None}}
RECORD = {"source": "file", "calibration": CALIBRATION, "provenance": {"schema": 1}, "reduction": REDUCTION}


def _applied(calibration, l2):
    """The applied calibration a reduction with `calibration` at `l2` stores (runs 1327 and 1328 used Si422)."""
    return AppliedCalibration(
        values=tuple(calibration[key] for key in SHIFT_PARAMETERS),
        errors=(UNKNOWN_ERROR,) * len(SHIFT_PARAMETERS),
        wavelength=calibration["Lambda"],
        wavelength_error=UNKNOWN_ERROR,
        l2=l2,
        mono=MonoSetting.Si422,
        source=CalibrationSource.FILE,
        status=1,
    )


def _copies(tmp_path, records, *, distances=(0.985, 0.985)):
    """Copies of the test project files, each given the calibration record (None: left historic) and the applied
    calibration at its distance, as a reduction writes both."""
    paths = []
    for original, record, l2 in zip(FILES, records, distances):
        path = tmp_path / original.split("/")[-1]
        shutil.copy(original, path)
        if record is not None:
            project = HidraProjectFile(str(path), HidraProjectFileMode.READWRITE)
            project.write_reduction_provenance(
                calibration_file="HB2B_CAL.json",
                vanadium_run=record.pop("vanadium", None),
                applied_calibration=record,
                applied=_applied(record["calibration"], l2),
            )
            project.save(verbose=False)
        paths.append(str(path))
    return paths


def _exported(model, tmp_path):
    out = tmp_path / "combined.h5"
    model.export_project_files(str(out))
    project = HidraProjectFile(str(out), HidraProjectFileMode.READONLY)
    record = project.read_reduction_provenance()
    project.close()
    return record


def test_same_calibration_is_combined_with_its_record(tmp_path):
    # Arrange
    paths = _copies(tmp_path, [dict(RECORD), dict(RECORD)])
    model = CombineRunsModel()

    # Act
    model.combine_project_files(paths)
    record = _exported(model, tmp_path)

    # Assert
    assert model.warnings == []
    assert record["source"] == "file" and record["calibration"] == CALIBRATION
    assert record["calibration_file"] == "HB2B_CAL.json"
    assert record["reduction"] == REDUCTION
    assert [source["file"] for source in record["sources"]] == paths


def test_combined_file_carries_applied_calibration(tmp_path):
    """The exported file carries the combined data's calibration and its hash, and loads with it (#1141)"""
    # Arrange
    paths = _copies(tmp_path, [dict(RECORD), dict(RECORD)])
    model = CombineRunsModel()
    model.combine_project_files(paths)
    out = tmp_path / "combined.h5"

    # Act
    model.export_project_files(str(out))
    project = HidraProjectFile(str(out), HidraProjectFileMode.READONLY)
    stored = project.read_applied_calibration()
    stored_hash = project.read_reduction_provenance()["calibration_hash"]
    project.close()

    # Assert
    combined = model._hidra_ws.get_applied_calibration()
    assert stored.to_dict() == combined.to_dict() and stored.source.value == "file"
    assert stored_hash == combined.content_hash


def test_different_calibrations_are_refused_before_loading(tmp_path):
    # Arrange
    paths = _copies(tmp_path, [dict(RECORD), dict(RECORD, calibration=dict(CALIBRATION, Lambda=1.5291))])
    model = CombineRunsModel()

    # Act / Assert - nothing combined
    with pytest.raises(CalibrationMismatchError, match="HB2B_1327.h5:.*\n.*HB2B_1328.h5:"):
        model.combine_project_files(paths)
    assert model._hidra_ws is None


def test_vanadium_difference_needs_approval(tmp_path):
    # Arrange
    paths = _copies(tmp_path, [dict(RECORD, vanadium="HB2B_931.h5"), dict(RECORD, vanadium="HB2B_932.h5")])
    model = CombineRunsModel()

    # Act / Assert
    with pytest.raises(ReductionMismatchError):
        model.combine_project_files(paths)
    model.combine_project_files(paths, accept_reduction_differences=True)
    record = _exported(model, tmp_path)
    assert "vanadium_run" not in record and "approved by the user" in record["warning"]


def test_same_record_at_another_distance_is_not_exported(tmp_path):
    """Files whose records pass CombineRuns' check but were reduced at different distances combine for viewing:
    the combined data carry no calibration, the warning names the file, and the export writes nothing (#1163 review,
    ekapadi D7)"""
    # Arrange - the same calibration record, applied at 0.985 m and 0.99 m
    paths = _copies(tmp_path, [dict(RECORD), dict(RECORD)], distances=(0.985, 0.99))
    model = CombineRunsModel()
    out = tmp_path / "combined.h5"

    # Act
    model.combine_project_files(paths)

    # Assert
    assert model.warnings == [f"{paths[1]} carries another calibration than the data before it"]
    with pytest.raises(RuntimeError, match="combines files whose calibrations differ"):
        model.export_project_files(str(out))
    assert not out.exists()


def test_historic_files_are_combined_and_flagged(tmp_path):
    """Files reduced before #1053 can be combined to look at, and are flagged; saving them is refused (#1141)"""
    # Arrange
    model = CombineRunsModel()
    out = tmp_path / "combined.h5"

    # Act
    model.combine_project_files(FILES)

    # Assert
    assert len(model.warnings) == 1 and "2 of 2 files have no calibration record" in model.warnings[0]
    with pytest.raises(RuntimeError, match="has no applied calibration.*reduce the data again"):
        model.export_project_files(str(out))
    assert not out.exists()


def test_mask_difference_needs_approval(tmp_path):
    """#1068: the same calibration with different masks is combined only once the user approves"""
    # Arrange
    masked = dict(REDUCTION, mask={"source": "file", "file": "/masks/HB2B_Mask.xml", "sha256": "ab" * 32})
    paths = _copies(tmp_path, [dict(RECORD), dict(RECORD, reduction=masked)])
    model = CombineRunsModel()

    # Act / Assert
    with pytest.raises(ReductionMismatchError, match="masks — no mask: HB2B_1327.h5; HB2B_Mask.xml"):
        model.combine_project_files(paths)
    assert model._hidra_ws is None
    model.combine_project_files(paths, accept_reduction_differences=True)
    record = _exported(model, tmp_path)
    assert "reduction" not in record and "different masks, approved by the user" in record["warning"]
    assert [source["record"]["reduction"] for source in record["sources"]] == [REDUCTION, masked]


@pytest.mark.parametrize("over_existing", [False, True], ids=["new-file", "overwrite"])
def test_failed_export_changes_no_file(tmp_path, monkeypatch, over_existing):
    """An export that fails once everything is written leaves an existing file as it was, and no new or temporary
    one (#1163 review)"""
    # Arrange
    model = CombineRunsModel()
    model.combine_project_files(_copies(tmp_path, [dict(RECORD), dict(RECORD)]))
    folder = tmp_path / "exported"
    folder.mkdir()
    out = folder / "combined.h5"
    if over_existing:
        out.write_bytes(b"an earlier file")
    write = HidraProjectFile.write_reduction_provenance

    def fail(self, *args, **kwargs):
        write(self, *args, **kwargs)
        raise RuntimeError("export failed")

    monkeypatch.setattr(HidraProjectFile, "write_reduction_provenance", fail)

    # Act
    with pytest.raises(RuntimeError, match="export failed"):
        model.export_project_files(str(out))

    # Assert
    assert [path.name for path in folder.iterdir()] == (["combined.h5"] if over_existing else [])
    if over_existing:
        assert out.read_bytes() == b"an earlier file"
