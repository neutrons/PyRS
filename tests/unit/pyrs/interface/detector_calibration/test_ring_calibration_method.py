"""Ring-based calibration in the calibration GUI (#1045): model and controller, no widgets

The GUI's ring path must give exactly what the pyrs-pixel-calibration driver gives for the same
settings, and Export writes the user's folder plus, with the shared flag, HB2B_Latest.json,
HB2B_Latest_<Si...>.json and <Si...>/HB2B_CAL_<time>.json.
"""

import json
import os
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from pyrs.calibration.pixel_refinement import PixelCalibration
from pyrs.core import MonoSetting  # type: ignore
from pyrs.core.detector_model import from_shift
from pyrs.interface.detector_calibration import detector_calibration_model as model_module
from pyrs.interface.detector_calibration.detector_calibration_crtl import DetectorCalibrationCrtl
from pyrs.interface.detector_calibration.detector_calibration_model import (
    DEFAULT_STRIPS,
    METHOD_FITCALIBRATION,
    METHOD_RING,
    DetectorCalibrationModel,
)
from pyrs.utilities.calibration_file_io import read_calibration_json_file
from tests.util.instrument_helpers import default_hb2b_geometry
from tests.util.ring_calibration_helpers import (
    SYNTHETIC_MONO,
    SYNTHETIC_TRUE_PARAMS,
    converged_synthetic_calibration,
    synthetic_calibration_workspace,
    use_cached_calibrate_rings,
)

# a full ring calibration of the synthetic run: its own serial tier (#1101)
pytestmark = pytest.mark.ring_calibration

TRUE_PARAMS = np.array(SYNTHETIC_TRUE_PARAMS)
MONO_WAVELENGTH = SYNTHETIC_MONO


@pytest.fixture(scope="module")
def workspace():
    ws = synthetic_calibration_workspace(default_hb2b_geometry(), TRUE_PARAMS)
    ws.set_wavelength(MONO_WAVELENGTH, False)
    return ws


@pytest.fixture(scope="module", autouse=True)
def shared_extraction():
    """Most tests here start with ``extract_rings`` on the same run and then test something else (#1101).
    The ring extraction under it is deterministic and takes 7-9 s, so the model's call to it is cached:
    the first call with given inputs runs it, later identical calls get a copy of its points, its strip
    fits and its warnings again. ``extract_rings`` itself still runs in every test. The key includes the
    run's sy and 2theta logs, which a test may change. The re-extraction rounds (``ring_rounds``) are not
    cached."""
    import copy
    import warnings

    real = model_module.extract_ring_points
    cache = {}

    def key(workspace, wavelength, calibration=None, **kwargs):
        logs = tuple(
            tuple(np.asarray(workspace.get_sample_log_values(name), dtype=float).round(12))
            for name in ("sy", "2theta")
        )
        mask = workspace.get_detector_mask(True)  # the default mask the extraction applies
        mask_digest = None if mask is None else hash(np.asarray(mask).tobytes())
        shift = None if calibration is None else tuple(from_shift(calibration))
        options = tuple(sorted((k, tuple(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in kwargs.items()))
        return id(workspace), float(wavelength), shift, options, logs, mask_digest

    def cached(workspace, wavelength, calibration=None, diagnostics=None, **kwargs):
        k = key(workspace, wavelength, calibration, **kwargs)
        if k not in cache:
            fits = []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                points = real(workspace, wavelength, calibration=calibration, diagnostics=fits, **kwargs)
            # the workspace is kept with its entry, so its id cannot be reused by another while cached
            cache[k] = (workspace, points, fits, [(w.message, w.category) for w in caught])
        _, points, fits, raised = cache[k]
        for message, category in raised:
            warnings.warn(message, category)
        if diagnostics is not None:
            diagnostics.extend(copy.deepcopy(fits))
        return copy.deepcopy(points)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_module, "extract_ring_points", cached)
        yield


def _model(workspace, method=METHOD_RING):
    """The GUI model over a loaded run (FitCalibration's object holds the converted run)"""
    gui_model = DetectorCalibrationModel(None)
    gui_model._calibration_obj = SimpleNamespace(
        _hidra_ws=workspace,
        monosetting=MonoSetting.Si422,
        calibration_array=np.r_[np.zeros(7), MONO_WAVELENGTH],
        calibration_error_array=np.full(8, -1.0),
        _calibstatus=1,
        set_keep_subrun_list=lambda keep: None,
    )
    gui_model._nexus_file = "synthetic"
    gui_model.set_method(method)
    return gui_model


@pytest.fixture(scope="module")
def refined(workspace):
    """The GUI's ring path with the driver's settings: default strips, recipe "iterate", trf"""
    gui_model = _model(workspace)
    gui_model.set_refinement_params("trf", 300)  # the GUI's default max nfev
    gui_model.extract_rings(DEFAULT_STRIPS)
    result = gui_model.calibrate_detector(["iterate", "", ""])
    return gui_model, result


def _driver():
    from pyrs.calibration import ring_driver

    return ring_driver


def _rounds_from_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the window's "iterate" rounds return the shared real calibration of this run, for tests of what the
    window does around them (#1101): what the rounds do is test_ring_rounds.py's. The calibration handed in is
    refined once, as the real rounds refine it in place, so a restore of it is a real restore."""

    def cached_rounds(
        calibration: PixelCalibration, workspace: Any, diagnostics: Optional[list] = None, **kwargs: Any
    ) -> PixelCalibration:
        calibration.iterate(passes=1, polish=False)
        result, fits = converged_synthetic_calibration()
        if diagnostics is not None:
            diagnostics[:] = fits
        return result

    monkeypatch.setattr(model_module, "continue_rounds", cached_rounds)


def test_ring_path_equals_the_driver(workspace, refined, tmp_path, monkeypatch):
    """The window's own ring path (extraction, "iterate" rounds, error estimate, Export) against the driver,
    whose ring calibration of the same run is the shared real one (#1101)"""

    # Arrange - the real driver, with the NeXus conversion replaced by the synthetic run
    class _Converter:
        def __init__(self, nexus_file, mask_file=None):
            pass

        def convert(self):
            return workspace

    monkeypatch.setattr("pyrs.core.nexus_conversion.NeXusConvertingApp", _Converter)
    calls = use_cached_calibrate_rings(monkeypatch)
    nexus = tmp_path / "HB2B_0001.nxs.h5"
    nexus.write_bytes(b"")
    driver_file = tmp_path / "driver.json"
    driver = _driver().run_calibration(str(nexus), str(driver_file), mask_file=None)
    # precondition: the driver asked for exactly the shared calibration (any drift in its settings fails here)
    assert [call["cached"] for call in calls] == [True]

    # Act
    gui_model, (values, errors, r_sum, rmse) = refined
    (gui_file,) = gui_model.export_calibration(str(tmp_path))

    # Assert - bit for bit, file and arrays; the provenance differs only in time and who ran it (#1053)
    np.testing.assert_array_equal(values[-1], driver.calibration_array)
    np.testing.assert_array_equal(errors[-1], driver.calibration_error_array)
    gui_json, driver_json = json.load(open(gui_file)), json.load(open(driver_file))
    gui_provenance, driver_provenance = gui_json.pop("provenance"), driver_json.pop("provenance")
    assert gui_json == driver_json
    # everything but when, by whom and through which interface is the same
    varying = {"created", "user", "host", "inputs", "start"}  # the start: same values, says who set it
    assert gui_provenance["start"]["values"] == driver_provenance["start"]["values"]
    assert {k: v for k, v in gui_provenance.items() if k not in varying} == {
        k: v for k, v in driver_provenance.items() if k not in varying
    }
    assert gui_provenance["inputs"]["interface"] == "PyRS detector calibration GUI"
    assert driver_provenance["inputs"]["driver"] == "pyrs.calibration.ring_driver"
    assert rmse == driver.stages[-1].rmse and errors[-1][6] == -1.0


def test_ring_recipe_steps_are_recorded(refined):
    gui_model, (values, _, _, _) = refined
    assert len(values) == 1  # empty routines are skipped
    x, y = gui_model.get_calibration_values(0, 7)
    np.testing.assert_array_equal(x, [0])
    np.testing.assert_array_equal(y, [values[0][7]])


def test_extract_rings_reports_points(workspace):
    # Act
    gui_model = _model(workspace)
    n_points, n_rings, rmse, r_sum = gui_model.extract_rings(3)

    # Assert
    assert n_points > 0 and n_rings > 0 and rmse > 0 and r_sum > 0
    assert f"{n_points} ring points on {n_rings} rings (3 strips per sub-run)" == gui_model.ring_summary


def test_excluded_sub_runs_not_extracted(workspace):
    # Arrange
    gui_model = _model(workspace)
    keep = np.ones(workspace.get_sub_runs().size, dtype=bool)
    keep[:2] = False
    gui_model.set_keep_subrun_list(keep)

    # Act
    gui_model.extract_rings(3)

    # Assert
    assert not {1, 2} & set(gui_model._ring_calibration.ring_points.sub_run.tolist())


@pytest.mark.parametrize("strips", [0, -3])
def test_extract_rings_bad_strips_raises(workspace, strips):
    with pytest.raises(ValueError, match="strips"):
        _model(workspace).extract_rings(strips)


def test_calibrate_before_extracting_raises(workspace):
    with pytest.raises(RuntimeError, match="extract the rings first"):
        _model(workspace).calibrate_detector(["iterate"])


def test_unknown_routine_raises(workspace):
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    with pytest.raises(ValueError, match="unknown recipe routines"):
        gui_model.calibrate_detector(["polish"])


def test_unknown_method_raises(workspace):
    with pytest.raises(ValueError, match="method must be one of"):
        _model(workspace).set_method("Best fit")


# ---------------------------------------------------------------- export


@pytest.fixture
def shared(tmp_path, monkeypatch):
    folder = tmp_path / "shared" / "CALIBRATION"
    folder.mkdir(parents=True)
    monkeypatch.setattr(model_module, "SHARED_CALIBRATION_DIR", str(folder))
    return folder


def _assert_calibration_file(path, values, errors):
    shift, shift_error, wavelength, wavelength_error, _ = read_calibration_json_file(str(path))
    written = [
        shift.center_shift_x,
        shift.center_shift_y,
        shift.center_shift_z,
        shift.rotation_x,
        shift.rotation_y,
        shift.rotation_z,
        shift.two_theta_0,
        wavelength,
    ]
    written_errors = [
        shift_error.center_shift_x,
        shift_error.center_shift_y,
        shift_error.center_shift_z,
        shift_error.rotation_x,
        shift_error.rotation_y,
        shift_error.rotation_z,
        shift_error.two_theta_0,
        wavelength_error,
    ]
    np.testing.assert_array_equal(written, values)
    np.testing.assert_array_equal(written_errors, errors)


def test_si511_export_uses_its_own_names(refined, tmp_path, shared, monkeypatch):
    """A run on Si511 is archived as Si511, no longer under Si333's names (#1163 review: Si511 was an alias)"""
    # Arrange
    gui_model, _ = refined
    monkeypatch.setattr(gui_model._calibration_obj, "monosetting", MonoSetting.getFromRotation(0.0))

    # Act
    written = gui_model.export_calibration(latest=False, latest_mono=True, archive=True)

    # Assert
    names = sorted(os.path.relpath(path, tmp_path) for path in written)
    archived = [name for name in names if os.path.basename(name).startswith("HB2B_CAL_")]
    assert len(archived) == 1 and os.path.dirname(archived[0]) == "shared/CALIBRATION/Si511"
    assert sorted(set(names) - set(archived)) == ["shared/CALIBRATION/HB2B_Latest_Si511.json"]


def test_export_writes_the_shared_files(refined, tmp_path, shared):
    # Arrange
    gui_model, _ = refined

    # Act
    written = gui_model.export_calibration(latest=True, latest_mono=True, archive=True)

    # Assert - three identical files, the ring-based result with its error codes
    names = sorted(os.path.relpath(path, tmp_path) for path in written)
    stamp = os.path.basename(written[0])[len("HB2B_CAL_") : -len(".json")]
    assert names == sorted(
        [
            "shared/CALIBRATION/HB2B_Latest.json",
            "shared/CALIBRATION/HB2B_Latest_Si422.json",
            f"shared/CALIBRATION/Si422/HB2B_CAL_{stamp}.json",
        ]
    )
    for path in written:
        _assert_calibration_file(
            path, gui_model.current_calibration_array, gui_model._ring_calibration.calibration_error_array
        )


def test_export_folder_writes_no_shared_file(refined, tmp_path, shared):
    gui_model, _ = refined
    written = gui_model.export_calibration(str(tmp_path))
    assert len(written) == 1 and os.path.dirname(written[0]) == str(tmp_path)
    assert not os.listdir(shared)


needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root can write read-only files")


@needs_permissions
def test_unwritable_shared_folder_writes_nothing(refined, tmp_path, shared):
    # Arrange
    gui_model, _ = refined
    shared.chmod(0o500)

    # Act / Assert - refused before anything is written
    try:
        with pytest.raises(PermissionError, match="nothing was written"):
            gui_model.export_calibration(latest=True, latest_mono=True, archive=True)
        assert not os.listdir(shared)
    finally:
        shared.chmod(0o700)


def test_export_missing_folder_raises(refined, tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        refined[0].export_calibration(str(tmp_path / "nowhere"))


def test_export_ring_before_refining_raises(workspace, tmp_path):
    with pytest.raises(RuntimeError, match="nothing has been refined"):
        _model(workspace).export_calibration(str(tmp_path))


def test_export_fitcalibration_result(workspace, tmp_path):
    # Arrange - FitCalibration's values, errors and status
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    gui_model._calibration_obj.calibration_array = TRUE_PARAMS.copy()
    gui_model._calibration_obj.calibration_error_array = np.full(8, 1e-4)

    # Act
    written = gui_model.export_calibration(str(tmp_path))

    # Assert
    _assert_calibration_file(written[0], TRUE_PARAMS, np.full(8, 1e-4))


# ---------------------------------------------------------------- controller


def test_controller_fit_peaks_dispatches_by_method(workspace):
    # Arrange
    gui_model = _model(workspace)
    controller = DetectorCalibrationCrtl(gui_model)

    # Act
    rmse, r_sum = controller.fit_diffraction_peaks(np.ones(11, dtype=bool), strips=3)

    # Assert - ring extraction ran; RMS and signed sum of its residuals at the starting geometry
    calibration = gui_model._ring_calibration
    residual = calibration.residual(calibration.calibration_array)
    assert rmse == pytest.approx(np.sqrt(np.mean(residual**2)))
    assert r_sum == pytest.approx(np.sum(residual))


# ---------------------------------------------------------------- picked ring points and rejected strips


@pytest.fixture(scope="module")
def strip0_masked():
    """A run whose detector rows 40-228 (strip 0 of 5) are masked: every sub-run rejects that strip"""
    ws = synthetic_calibration_workspace(default_hb2b_geometry(), TRUE_PARAMS)
    ws.set_wavelength(MONO_WAVELENGTH, False)
    mask = np.ones((1024, 1024))
    mask[:, 40:229] = 0
    ws.set_detector_mask(mask.ravel(), True)
    return ws


def test_ring_point_marks_are_the_extracted_points(refined):
    # Arrange
    gui_model, _ = refined
    points = gui_model._ring_calibration.ring_points

    # Act
    accepted, _ = gui_model.ring_point_marks(2)

    # Assert - exactly the sub-run's ring points, each described
    in_sub_run = points.sub_run == 2
    np.testing.assert_array_equal(accepted.index_0, points.index_0[in_sub_run])
    np.testing.assert_array_equal(accepted.index_1, points.index_1[in_sub_run])
    from pyrs.calibration.pixel_calibration_plots import hkl_label

    structure = {"Ni": "FCC", "Fe": "BCC", "Mo": "BCC"}
    expected = [
        f"{p} {hkl_label(int(n), structure[p])}, strip "
        for p, n in zip(points.powder[in_sub_run], points.hkl_squared[in_sub_run])
    ]
    assert all(text.startswith(label) and "2θ" in text for text, label in zip(accepted.text, expected))


def test_rejected_strips_marked_where_the_ring_was_sought(strip0_masked):
    # Arrange
    gui_model = _model(strip0_masked)
    gui_model.extract_rings(5)

    # Act
    _, rejected = gui_model.ring_point_marks(1)

    # Assert - strip 0 on its centre row, at the ring's column; described with the reason
    assert rejected.text and all("strip 1: rejected, band has no unmasked pixels" in t for t in rejected.text)
    np.testing.assert_array_equal(rejected.index_1, (40 + 229 - 1) / 2.0)
    assert np.all((rejected.index_0 > 0) & (rejected.index_0 < 1023))


def test_ring_point_marks_need_the_ring_method(workspace):
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    assert gui_model.ring_point_marks(1) is None and not gui_model.has_ring_points


def test_current_geometry_before_ring_extraction_is_the_start(workspace):
    # The default "Current calibration" geometry is usable before Fit Peaks: the window's start values
    np.testing.assert_array_equal(_model(workspace).current_calibration_array, np.r_[np.zeros(7), MONO_WAVELENGTH])


# ---------------------------------------------------------------- review fixes (PR #1046)


def _stand_in(workspace, status=1):
    return SimpleNamespace(
        _hidra_ws=workspace,
        monosetting=MonoSetting.Si422,
        calibration_array=TRUE_PARAMS.copy(),
        calibration_error_array=np.full(8, 1e-4),
        _calibstatus=status,
        set_keep_subrun_list=lambda keep: None,
    )


def test_new_run_clears_ring_state(workspace, monkeypatch, tmp_path):
    # Arrange - a ring-based result from run A, then load run B
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    _rounds_from_cache(monkeypatch)
    gui_model.calibrate_detector(["iterate"])
    monkeypatch.setattr(model_module, "FitCalibration", lambda **kwargs: _stand_in(workspace))

    # Act
    gui_model._init_calibration("run_B.nxs.h5")

    # Assert - nothing of run A can be drawn, refined further or exported
    assert not gui_model.has_ring_points and gui_model.ring_point_marks(1) is None
    assert gui_model.ring_summary == "" and gui_model.calibration_warnings == []
    with pytest.raises(RuntimeError, match="nothing has been refined"):
        gui_model.export_calibration(str(tmp_path))
    with pytest.raises(RuntimeError, match="extract the rings first"):
        gui_model.calibrate_detector(["iterate"])


@pytest.mark.parametrize("status, match", [(-1, "has not been refined"), (0, "before converging")])
def test_export_refuses_unrefined_or_unconverged(workspace, tmp_path, status, match):
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    gui_model._calibration_obj = _stand_in(workspace, status)
    with pytest.raises(RuntimeError, match=match):
        gui_model.export_calibration(str(tmp_path))
    assert not os.listdir(tmp_path)


def test_unconverged_ring_result_warns_and_cannot_export(workspace, tmp_path):
    # Arrange - max nfev 1: every stage stops early
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    gui_model.set_refinement_params("trf", 1)

    # Act
    gui_model.calibrate_detector(["shifts"])

    # Assert
    assert any("before converging" in w for w in gui_model.calibration_warnings)
    with pytest.raises(RuntimeError, match="status 0"):
        gui_model.export_calibration(str(tmp_path))


def test_partial_recipe_moves_only_its_parameters(workspace):
    # Arrange
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    start = gui_model.current_calibration_array

    # Act - only the wavelength is refined; the errors must not re-fit the geometry
    values, errors, _, _ = gui_model.calibrate_detector(["wavelength"])

    # Assert
    np.testing.assert_array_equal(values[-1][:7], start[:7])
    assert values[-1][7] != start[7]
    assert errors[-1][6] == -1.0 and np.all(errors[-1][[0, 1, 2, 3, 4, 5, 7]] > 0)


def test_failed_stage_restores_the_calibration(workspace):
    # Arrange - Shift_z 0.1 m: inside CalibrateShift's +/-0.15, outside CalibrateGeometry's +/-0.05
    gui_model = _model(workspace)
    start = np.r_[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, MONO_WAVELENGTH]
    gui_model.set_calibration_params(start)
    gui_model.extract_rings(3)
    n_stages, n_history = len(gui_model._ring_calibration.stages), len(gui_model._ring_history)

    # Act - the wavelength stage runs, then the geometry stage refuses its start
    with pytest.raises(ValueError, match="starting value outside bounds"):
        gui_model.calibrate_detector(["wavelength", "geometry"])

    # Assert - back to before the recipe
    np.testing.assert_array_equal(gui_model.current_calibration_array, start)
    assert len(gui_model._ring_calibration.stages) == n_stages and len(gui_model._ring_history) == n_history


def test_export_writes_archive_before_latest_atomically(refined, tmp_path, shared):
    # Arrange
    gui_model, _ = refined

    # Act
    written = gui_model.export_calibration(latest=True, latest_mono=True, archive=True)

    # Assert - archive, per-monochromator, and HB2B_Latest.json last; no temporary files left
    assert [os.path.relpath(p, tmp_path).split("/HB2B_CAL_")[0] for p in written] == [
        "shared/CALIBRATION/Si422",
        "shared/CALIBRATION/HB2B_Latest_Si422.json",
        "shared/CALIBRATION/HB2B_Latest.json",
    ]
    for folder in (shared, shared / "Si422"):
        assert not [name for name in os.listdir(folder) if name.startswith(".")]
    # rw-rw-r--: anyone who may write the folder may replace it, everyone may read it
    assert all(os.stat(p).st_mode & 0o777 == 0o664 for p in written)
    assert os.stat(shared / "Si422").st_mode & 0o7777 == 0o2775  # the archive folder it created


def test_export_replaces_a_read_only_latest(refined, tmp_path, shared):
    """Folder write access is enough to replace HB2B_Latest.json, whoever wrote it and whatever its mode"""
    # Arrange - someone else's read-only HB2B_Latest.json
    gui_model, _ = refined
    latest = shared / "HB2B_Latest.json"
    latest.write_text("{}")
    latest.chmod(0o444)

    # Act
    gui_model.export_calibration(latest=True, archive=True)

    # Assert - replaced, and now rw-rw-r--
    assert json.loads(latest.read_text())["Lambda"] == gui_model.current_calibration_array[7]
    assert os.stat(latest).st_mode & 0o777 == 0o664


@needs_permissions
def test_export_read_only_folder_writes_no_shared_copy(refined, tmp_path, shared):
    # Arrange - a writable HB2B_Latest.json in a folder this user may not write: it cannot be replaced
    gui_model, _ = refined
    latest = shared / "HB2B_Latest.json"
    latest.write_text("{}")
    latest.chmod(0o666)
    shared.chmod(0o555)

    # Act / Assert - refused before any shared file is written
    try:
        with pytest.raises(PermissionError, match="HB2B_Latest.json"):
            gui_model.export_calibration(latest=True, latest_mono=True, archive=True)
        assert sorted(os.listdir(shared)) == ["HB2B_Latest.json"] and latest.read_text() == "{}"
    finally:
        shared.chmod(0o755)


def _fit_stand_in(workspace, statuses, fail_on=None):
    """A FitCalibration stand-in whose recipe stages set the given statuses (or raise)."""
    fit = _stand_in(workspace, status=-1)
    fit.residual_sum, fit.residual_rmse = 0.01, 0.002

    def stage(name, status):
        def run():
            if name == fail_on:
                raise RuntimeError(f"{name} failed")
            fit._calibstatus = status

        return run

    for name, status in statuses.items():
        setattr(fit, name, stage(name, status))
    return fit


def test_export_refuses_an_unconverged_earlier_stage(workspace, tmp_path):
    # Arrange - FitCalibration: the wavelength stage stops at max nfev, the shift stage then converges
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    gui_model._calibration_obj = _fit_stand_in(workspace, {"calibrate_wave_length": 0, "CalibrateShift": 1})

    # Act
    gui_model.calibrate_detector(["wavelength", "shifts"])

    # Assert - the last status is 1, but a stage did not converge
    exportable, text = gui_model.export_description()
    assert not exportable and "status 0" in text
    with pytest.raises(RuntimeError, match="status 0"):
        gui_model.export_calibration(str(tmp_path))


def test_ring_export_refuses_an_unconverged_earlier_stage(workspace, tmp_path):
    # Arrange - ring-based: one stage at max nfev 1, a later one converging
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    gui_model.set_refinement_params("trf", 1)
    gui_model.calibrate_detector(["shifts"])
    gui_model.set_refinement_params("trf", 300)

    # Act
    gui_model.calibrate_detector(["wavelength"])

    # Assert
    assert gui_model._ring_calibration.calibration_status > 0
    with pytest.raises(RuntimeError, match="status 0"):
        gui_model.export_calibration(str(tmp_path))


def test_failed_fitcalibration_recipe_is_not_exportable(workspace, tmp_path):
    # Arrange
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    gui_model._calibration_obj = _fit_stand_in(
        workspace, {"CalibrateShift": 1, "CalibrateRotation": 1}, fail_on="CalibrateRotation"
    )

    # Act - the shift stage changed the calibration, then the rotation stage fails
    with pytest.raises(RuntimeError, match="CalibrateRotation failed"):
        gui_model.calibrate_detector(["shifts", "rotations"])

    # Assert
    with pytest.raises(RuntimeError, match="failed partway"):
        gui_model.export_calibration(str(tmp_path))


def test_export_description_names_method_and_status(refined, workspace):
    exportable, text = refined[0].export_description()
    assert exportable and text.startswith("Ring-based calibration (status ") and "λ = " in text
    exportable, text = _model(workspace).export_description()
    assert not exportable and "cannot be exported" in text


def test_failed_recipe_keeps_its_warnings(workspace):
    # Arrange - the wavelength stage stops at max nfev (warns), then the geometry stage refuses its start
    gui_model = _model(workspace)
    gui_model.set_calibration_params(np.r_[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, MONO_WAVELENGTH])
    gui_model.extract_rings(3)
    gui_model.set_refinement_params("trf", 1)

    # Act
    with pytest.raises(ValueError, match="outside bounds"):
        gui_model.calibrate_detector(["wavelength", "geometry"])

    # Assert - this run's warning, not the previous run's list
    assert any("calibrate_wave_length" in w and "before converging" in w for w in gui_model.calibration_warnings)


@pytest.mark.parametrize("call", ["set_calibration_params", "set_refinement_params"])
def test_no_run_loaded_raises(call):
    args = (np.r_[np.zeros(7), MONO_WAVELENGTH],) if call == "set_calibration_params" else ("trf", 300)
    with pytest.raises(RuntimeError, match="load a calibration run first"):
        getattr(DetectorCalibrationModel(None), call)(*args)


def test_skipped_sub_runs_are_reported(workspace):
    # Arrange - sub-run 2 moved to an sy with no powder
    sy = np.array(workspace.get_sample_log_values("sy"), dtype=float)
    sub_runs = np.arange(1, sy.size + 1)
    workspace.set_sample_log("sy", sub_runs, np.r_[sy[0], 40.0, sy[2:]])
    gui_model = _model(workspace)

    # Act
    try:
        gui_model.extract_rings(3)
    finally:
        workspace.set_sample_log("sy", sub_runs, sy)

    # Assert
    assert any("sub-run 2" in w for w in gui_model.extraction_warnings)
    assert "1 warning(s)" in gui_model.ring_summary


def test_keep_list_length_must_match(workspace):
    gui_model = _model(workspace)
    gui_model.set_keep_subrun_list([True, False])
    with pytest.raises(ValueError, match="keep flags"):
        gui_model.extract_rings(3)


# ---------------------------------------------------------------- provenance (#1053)


def test_export_writes_the_same_provenance_to_every_file(refined, tmp_path, shared):
    # Arrange
    gui_model, _ = refined

    # Act
    written = gui_model.export_calibration(latest=True, latest_mono=True, archive=True)

    # Assert - one block, identical in the three shared files
    from pyrs.utilities.calibration_file_io import read_calibration_provenance

    blocks = [read_calibration_provenance(path) for path in written]
    assert len(written) == 3 and all(block == blocks[0] for block in blocks)
    from pyrs.utilities.calibration_file_io import geometry_to_dict, read_calibration_geometry

    expected = geometry_to_dict(workspace_geometry := gui_model._calibration_obj._hidra_ws.get_instrument_setup())
    assert all(geometry_to_dict(read_calibration_geometry(path)) == expected for path in written)
    assert workspace_geometry.detector_size == (1024, 1024)
    block = blocks[0]
    assert block["method"] == "ring" and block["inputs"]["interface"] == "PyRS detector calibration GUI"
    assert block["inputs"]["recipes"] == [["iterate"]]
    assert block["inputs"]["monochromator"] == "Si422"
    assert block["inputs"]["extraction"]["strips"] == DEFAULT_STRIPS
    assert [step["routine"] for step in block["steps"]] == [s.name for s in gui_model._ring_calibration.stages]


def test_new_start_drops_earlier_steps_and_recipes(workspace):
    # Arrange
    gui_model = _model(workspace)
    gui_model.extract_rings(3)
    gui_model.calibrate_detector(["shifts"])
    assert gui_model.export_provenance()["steps"]

    # Act - the user sets a new starting calibration
    gui_model.set_calibration_params(gui_model.current_calibration_array)

    # Assert
    block = gui_model.export_provenance()
    assert block["steps"] == [] and block["inputs"]["recipes"] == []
    assert block["start"]["source"] == model_module.GUI_START


def test_provenance_failure_does_not_block_export(refined, tmp_path, monkeypatch):
    # Arrange
    gui_model, _ = refined

    def broken(inputs=None):
        raise RuntimeError("no residual")

    monkeypatch.setattr(gui_model._ring_calibration, "provenance", broken)

    # Act
    with pytest.warns(UserWarning, match="provenance could not be built"):
        (path,) = gui_model.export_calibration(str(tmp_path))
    assert gui_model.provenance_problem and "no residual" in gui_model.provenance_problem

    # Assert - the calibration is written, with the reason in place of the provenance
    from pyrs.utilities.calibration_file_io import read_calibration_provenance

    _assert_calibration_file(
        path, gui_model.current_calibration_array, gui_model._ring_calibration.calibration_error_array
    )
    assert (
        read_calibration_provenance(path)["error"]
        == "calibration provenance could not be built: RuntimeError: no residual"
    )


def test_peak_fit_export_passes_the_recipes(workspace, tmp_path):
    # Arrange
    gui_model = _model(workspace, METHOD_FITCALIBRATION)
    received = {}

    def provenance(inputs=None):
        received["inputs"] = inputs
        return {"method": "peak-fit"}

    gui_model._calibration_obj.provenance = provenance
    gui_model._fit_recipes = [["wavelength", "shifts"]]

    # Act
    block = gui_model.export_provenance()

    # Assert
    assert received["inputs"]["recipes"] == [["wavelength", "shifts"]]
    assert received["inputs"]["interface"] == "PyRS detector calibration GUI"
    assert block == {"method": "peak-fit"}


def test_failed_recipe_is_not_in_the_provenance(workspace, monkeypatch):
    """#1053 review (F3): a recipe that failed and was rolled back is not part of the calibration"""
    # Arrange
    gui_model = _model(workspace)
    gui_model.extract_rings(3)

    def fails(*args, **kwargs):
        raise ValueError("starting value outside bounds")

    monkeypatch.setattr(gui_model._ring_calibration, "CalibrateShift", fails)

    # Act
    with pytest.raises(ValueError, match="outside bounds"):
        gui_model.calibrate_detector(["shifts"])
    block = gui_model.export_provenance()

    # Assert
    assert block["inputs"]["recipes"] == [] and block["steps"] == []


def test_iterate_extracts_again_until_converged(refined):
    """#1038: "iterate" extracts the rings again at the refined geometry; the export records every round"""
    # Arrange
    gui_model, _ = refined

    # Act
    provenance = gui_model.export_provenance()

    # Assert
    rounds = gui_model._ring_calibration.extraction_rounds
    assert len(rounds) >= 2 and provenance["extraction_rounds"] == rounds
    assert provenance["inputs"]["extraction"]["rounds"] == len(rounds)
    assert provenance["inputs"]["extraction"]["max_rounds"] == gui_model.max_rounds
    assert f"extracted {len(rounds)} times" in gui_model.ring_summary


def test_iterate_marks_show_the_last_rounds_points(refined):
    # Arrange
    gui_model, _ = refined

    # Act - the extraction geometry is the previous round's, which found the current points
    expected = np.asarray(gui_model._ring_calibration.extraction_rounds[-2]["values"])[:7]

    # Assert
    np.testing.assert_allclose(from_shift(gui_model._ring_extraction_shift), expected)


def test_one_round_keeps_the_extracted_points(workspace):
    """Rounds = 1 is "iterate" before #1038: the points of Fit Peaks are refined, never extracted again"""
    # Arrange
    gui_model = _model(workspace)
    gui_model.set_max_rounds(1)
    gui_model.extract_rings(DEFAULT_STRIPS)
    extracted = gui_model._ring_calibration.ring_points

    # Act
    gui_model.calibrate_detector(["iterate"])

    # Assert
    assert gui_model._ring_calibration.ring_points is extracted
    assert len(gui_model._ring_calibration.extraction_rounds) == 1


def _ring_state(gui_model):
    """Everything a ring recipe may change, to compare before and after a failure"""
    calibration = gui_model._ring_calibration
    return {
        "calibration": calibration,
        "values": calibration.calibration_array.tolist(),
        "rounds": calibration.extraction_rounds,
        "converged": calibration.extraction_converged,
        "diagnostics": gui_model._ring_diagnostics,
        "shift": gui_model._ring_extraction_shift,
        "extraction": dict(gui_model._ring_extraction),
        "summary": gui_model.ring_summary,
        "history": len(gui_model._ring_history),
    }


@pytest.mark.parametrize("rounds", [1, 10], ids=["one-round", "rounds"])
def test_failed_recipe_after_iterate_restores_all(workspace, monkeypatch, rounds):
    """A recipe failing after "iterate" goes back to the calibration, points and records before it"""
    # Arrange
    gui_model = _model(workspace)
    gui_model.set_max_rounds(rounds)
    gui_model.extract_rings(DEFAULT_STRIPS)
    before = _ring_state(gui_model)
    if rounds > 1:  # several rounds change the plots' state too; the one-round case runs for real
        _rounds_from_cache(monkeypatch)

    def failing(self, *args, **kwargs):
        raise RuntimeError("error estimate failed")

    monkeypatch.setattr(model_module.PixelCalibration, "estimate_errors", failing)

    # Act
    with pytest.raises(RuntimeError, match="error estimate failed"):
        gui_model.calibrate_detector(["iterate"])

    # Assert
    assert _ring_state(gui_model) == before


def test_failed_reextraction_restores_all(workspace, monkeypatch):
    """An extraction failing in a later round of "iterate" leaves the GUI as before the recipe"""
    # Arrange
    from pyrs.calibration import ring_rounds

    gui_model = _model(workspace)
    gui_model.extract_rings(DEFAULT_STRIPS)
    before = _ring_state(gui_model)

    def failing(*args, **kwargs):
        raise ValueError("no ring point found")

    monkeypatch.setattr(ring_rounds, "extract_ring_points", failing)

    # Act
    with pytest.raises(ValueError, match="no ring point found"):
        gui_model.calibrate_detector(["iterate"])

    # Assert
    assert _ring_state(gui_model) == before


@pytest.mark.parametrize("rounds", [0, -2])
def test_rounds_below_one_raises(workspace, rounds):
    # Act / Assert
    with pytest.raises(ValueError, match="at least 1"):
        _model(workspace).set_max_rounds(rounds)


def test_controller_passes_the_rounds(workspace):
    # Arrange
    gui_model = _model(workspace)

    # Act
    DetectorCalibrationCrtl(gui_model).set_max_rounds("4")

    # Assert
    assert gui_model.max_rounds == 4


def test_default_method_is_ring_based():
    """#1038: the GUI opens on the ring-based calibration, listed first; FitCalibration stays available"""
    # Act
    gui_model = DetectorCalibrationModel(None)

    # Assert
    assert gui_model.method == METHOD_RING == model_module.DEFAULT_METHOD
    assert model_module.CALIBRATION_METHODS == (METHOD_RING, METHOD_FITCALIBRATION)


# ---------------------------------------------------------------- export targets (#1087)


@pytest.mark.parametrize(
    "targets, match",
    [
        ({}, "at least one target"),
        ({"folder": "x", "archive": True}, "exclusive"),
        ({"folder": "x", "latest": True, "archive": True}, "exclusive"),
        ({"latest": True}, "requires the archive"),
        ({"latest_mono": True}, "requires the archive"),
    ],
    ids=["nothing", "folder-and-archive", "folder-and-latest", "latest-alone", "latest-mono-alone"],
)
def test_export_target_rules_raise(refined, shared, targets, match):
    """User decisions: a target is needed, folder and shared are exclusive, a latest file is archived"""
    # Act / Assert - refused before anything is written
    with pytest.raises(ValueError, match=match):
        refined[0].export_calibration(**targets)
    assert not os.listdir(shared)


@pytest.mark.parametrize(
    "targets, expected",
    [
        ({"archive": True}, ["Si422"]),
        ({"latest_mono": True, "archive": True}, ["Si422", "HB2B_Latest_Si422.json"]),
        ({"latest": True, "archive": True}, ["Si422", "HB2B_Latest.json"]),
    ],
    ids=["archive-only", "latest-mono", "latest"],
)
def test_export_writes_only_the_chosen_targets(refined, shared, targets, expected):
    # Act
    written = refined[0].export_calibration(**targets)

    # Assert - in order, the archive first
    assert [os.path.relpath(path, shared).split("/HB2B_CAL_")[0] for path in written] == expected
    assert sorted(os.listdir(shared)) == sorted(expected)


def _capture_log(monkeypatch):
    lines = []
    monkeypatch.setattr(
        model_module, "_LOG", SimpleNamespace(notice=lines.append, warning=lines.append, error=lines.append)
    )
    return lines


def test_export_logs_the_files_written(refined, shared, monkeypatch):
    """Decision 4: one log line per export, listing every file written"""
    # Arrange
    lines = _capture_log(monkeypatch)

    # Act
    written = refined[0].export_calibration(latest=True, archive=True)

    # Assert
    assert len(lines) == 1 and all(path in lines[0] for path in written)


def test_unwritable_export_is_not_logged(refined, shared, monkeypatch):
    """The guard for the user decision: the not-writable refusal once logged; it is only shown to the user"""
    # Arrange - unwritable whoever runs the test (root bypasses a folder's mode)
    lines = _capture_log(monkeypatch)
    monkeypatch.setattr(model_module, "_writable", lambda target: False)

    # Act / Assert
    with pytest.raises(PermissionError, match="HB2B_Latest.json"):
        refined[0].export_calibration(latest=True, archive=True)
    assert lines == [] and not os.listdir(shared)


@pytest.mark.parametrize(
    "targets, error",
    [
        ({}, ValueError),
        ({"latest": True}, ValueError),
        ({"folder": "/nonexistent/pyrs-export"}, FileNotFoundError),
    ],
    ids=["nothing", "latest-alone", "missing-folder"],
)
def test_refused_export_is_not_logged(refined, shared, monkeypatch, targets, error):
    """User decision: a refusal is shown to the user (its error), not logged; nothing is written. These
    refusals were never logged; test_unwritable_export_is_not_logged guards the one that was"""
    # Arrange
    lines = _capture_log(monkeypatch)

    # Act / Assert
    with pytest.raises(error):
        refined[0].export_calibration(**targets)
    assert lines == [] and not os.listdir(shared)


def test_unrefined_export_is_not_logged(workspace, shared, monkeypatch):
    # Arrange - nothing refined yet
    lines = _capture_log(monkeypatch)

    # Act / Assert
    with pytest.raises(RuntimeError):
        _model(workspace).export_calibration(archive=True)
    assert lines == [] and not os.listdir(shared)


def test_partial_write_names_what_was_written(refined, shared, monkeypatch):
    """The archive is written, then HB2B_Latest.json fails: the error and the log name the archive"""
    # Arrange
    lines = _capture_log(monkeypatch)
    real_write = model_module._write_atomically

    def failing(*args, **kwargs):
        if any(str(arg).endswith("HB2B_Latest.json") for arg in (*args, *kwargs.values())):
            raise OSError("disk full")
        real_write(*args, **kwargs)

    monkeypatch.setattr(model_module, "_write_atomically", failing)

    # Act
    with pytest.raises(OSError, match="written so far") as failure:
        refined[0].export_calibration(latest=True, latest_mono=True, archive=True)

    # Assert - the archive and the monochromator's latest are named as written, the failed file is not; one error line
    (archived,) = os.listdir(shared / "Si422")
    for report in (str(failure.value).split("written so far:")[1], lines[0].split("written:")[1]):
        assert archived in report and "HB2B_Latest_Si422.json" in report and "HB2B_Latest.json" not in report
    assert not (shared / "HB2B_Latest.json").exists() and len(lines) == 1


@pytest.mark.parametrize("method", [METHOD_RING, METHOD_FITCALIBRATION])
def test_tth0_routine_is_refused(workspace, method):
    """2theta_0 is held at 0 in a single-run calibration (#1090): a recipe asking to refine it alone is refused
    before any routine runs"""
    # Arrange
    gui_model = _model(workspace, method)
    before = gui_model.current_calibration_array

    # Act / Assert
    with pytest.raises(ValueError, match="2theta_0, which is held at 0"):
        gui_model.calibrate_detector(["shifts", "tth0"])
    np.testing.assert_array_equal(gui_model.current_calibration_array, before)


# ---------------------------------------------------------------- the NeXus copy (#1098 step 3)


def _calibration_values(path):
    from pyrs.utilities.calibration_file_io import read_calibration_values

    return list(read_calibration_values(str(path)).values())


def test_export_nexus_copy_beside_the_folder_copy(refined, tmp_path):
    from pyrs.utilities.calibration_nexus import read_calibration_nexus_diagnostics

    # Arrange
    gui_model, _ = refined

    # Act
    written = gui_model.export_calibration(str(tmp_path), nexus=True)

    # Assert - the JSON, then the NeXus copy of the same calibration with the ring diagnostics
    json_file, nexus_file = written
    assert nexus_file == json_file[: -len(".json")] + ".nxs" and gui_model.nexus_problem is None
    assert _calibration_values(nexus_file) == _calibration_values(json_file)
    assert {"ring_points", "strip_fits"} <= set(read_calibration_nexus_diagnostics(nexus_file)["tables"])


def test_export_nexus_copy_beside_the_archive_only(refined, tmp_path, shared):
    # Arrange
    gui_model, _ = refined

    # Act
    written = gui_model.export_calibration(latest=True, archive=True, nexus=True)

    # Assert - the latest file stays JSON only (#1054 decision)
    archive, latest, nexus_file = written
    assert os.path.basename(latest) == "HB2B_Latest.json"
    assert nexus_file == archive[: -len(".json")] + ".nxs"
    assert sorted(os.listdir(os.path.dirname(archive))) == sorted(map(os.path.basename, (archive, nexus_file)))


def test_failed_nexus_copy_keeps_the_json(refined, tmp_path, monkeypatch):
    """User decision (#1098): the JSON decides success; a failed NeXus copy leaves nothing and says why"""
    from pyrs.utilities import calibration_nexus

    # Arrange
    gui_model, _ = refined

    def failing(file_name, *args, **kwargs):
        with open(file_name, "w") as partial:
            partial.write("half a file")
        raise OSError("disk full")

    monkeypatch.setattr(calibration_nexus, "write_calibration_nexus", failing)

    # Act
    written = gui_model.export_calibration(str(tmp_path), nexus=True)

    # Assert
    assert [os.path.basename(path) for path in written] == os.listdir(tmp_path)  # no .nxs, no temporary file
    assert written[0].endswith(".json") and "disk full" in gui_model.nexus_problem
    assert "was not written" in gui_model.nexus_problem


def test_nexus_copy_without_diagnostics_says_so(refined, tmp_path, monkeypatch):
    from pyrs.utilities.calibration_nexus import read_calibration_nexus_diagnostics

    # Arrange
    gui_model, _ = refined

    def no_diagnostics(*args, **kwargs):
        raise RuntimeError("strip fits lost")

    monkeypatch.setattr(model_module.PixelCalibration, "diagnostics", no_diagnostics)

    # Act
    json_file, nexus_file = gui_model.export_calibration(str(tmp_path), nexus=True)

    # Assert - the calibration is written; its diagnostics are not, and the user is told
    assert _calibration_values(nexus_file) == _calibration_values(json_file)
    assert read_calibration_nexus_diagnostics(nexus_file) is None
    assert "no diagnostics" in gui_model.nexus_problem and "strip fits lost" in gui_model.nexus_problem
