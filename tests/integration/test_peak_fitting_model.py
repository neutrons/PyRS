"""Integration tests for `PeakFittingModel` -- suffix-dispatched NXstress/.h5
save-load and the `PyRsCore.register_hidra_workspace` session hookup.

Each test drives `PeakFittingModel` together with a second component -- NXstress
or `HidraProjectFile`, and `PyRsCore`'s session registry -- writing real HDF5
through `nexusformat`/`h5py`. That is a multi-component workflow, so these are
`integration` even though the data is synthetic and the files land in `tmp_path`
(see CLAUDE.md's marker definitions).

Nothing here needs a display; the display-requiring tests for the same model
live in `tests/ui/test_peak_fitting_model.py`.
"""

from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyrs.core.monosetting import MonoSetting
from pyrs.core.pyrscore import PyRsCore
from pyrs.core.workspaces import HidraWorkspace
from pyrs.interface.peak_fitting.peak_fitting_model import PeakFittingModel
from pyrs.peaks.peak_collection import PeakCollection
from pyrs.peaks.peak_fit_engine import FitResult
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore

pytestmark = pytest.mark.integration


@pytest.fixture
def peak_model() -> PeakFittingModel:
    return PeakFittingModel(PyRsCore())


class TestPeakFittingModelNXstressRoundtrip:
    def test_save_fit_result_nxstress_roundtrip_matches_workspace_and_peaks(
        self,
        peak_model: PeakFittingModel,
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
        tmp_path: Path,
    ) -> None:
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        n_subrun = len(ws.get_sub_runs())
        peak = minimal_PeakCollection(N_subrun=n_subrun)

        peak_model.hidra_workspace = ws
        peak_model._project_name = "test_project"

        peak_model.fit_result = FitResult(peakcollections=[peak], fitted=None, difference=None)

        out_path = tmp_path / "roundtrip.nxs"
        peak_model.save_fit_result(str(out_path))
        assert out_path.exists()

        reloaded = PeakFittingModel(PyRsCore())
        reloaded.load_hidra_project(str(out_path))

        assert reloaded.hidra_workspace is not None
        assert len(reloaded.hidra_workspace.get_sub_runs()) == n_subrun
        assert reloaded._curr_file_name == str(out_path)

        # Phase-1 scope: fitted/difference stay None (documented limitation) -- see
        # the guard in PeakFittingCrtl.plot_diff_and_fitted_data, covered by
        # tests/ui/test_peak_fitting_model.py.
        assert reloaded.fit_result is not None
        assert reloaded.fit_result.fitted is None
        assert reloaded.fit_result.difference is None
        assert len(reloaded.fit_result.peakcollections) == 1

    def test_load_hidra_project_multiple_nxstress_files_raises_value_error(
        self, peak_model: PeakFittingModel, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError):
            peak_model.load_hidra_project([str(tmp_path / "a.nxs"), str(tmp_path / "b.nxs")])

    @pytest.mark.parametrize("names", [["a.nxs", "b.h5"], ["a.h5", "b.nxs"]], ids=["nxs-first", "nxs-last"])
    def test_load_hidra_project_mixed_selection_raises(
        self, peak_model: PeakFittingModel, tmp_path: Path, names: list
    ) -> None:
        """A `.nxs` anywhere in a multi-file selection is refused before anything
        is loaded or changed -- it used to be checked only in first place."""
        # Act
        with pytest.raises(
            ValueError, match=r"must be loaded on its own: this selection of 2 files includes [ab]\.nxs"
        ):
            peak_model.load_hidra_project([str(tmp_path / name) for name in names])

        # Assert
        assert peak_model.hidra_workspace is None
        assert peak_model._curr_file_name is None

    def test_save_fit_result_legacy_after_nxstress_load_raises(
        self,
        peak_model: PeakFittingModel,
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
        tmp_path: Path,
    ) -> None:
        """A legacy save copies the loaded file and patches it, which cannot work
        for an NXstress file: refused, and nothing is written."""
        # Arrange
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        peak_model.hidra_workspace = ws
        peak_model.fit_result = FitResult(
            peakcollections=[minimal_PeakCollection(N_subrun=len(ws.get_sub_runs()))], fitted=None, difference=None
        )
        nxs_path = tmp_path / "source.nxs"
        peak_model.save_fit_result(str(nxs_path))
        peak_model.load_hidra_project(str(nxs_path))
        out_path = tmp_path / "saved.h5"

        # Act / Assert
        with pytest.raises(ValueError, match="loaded from an NXstress file"):
            peak_model.save_fit_result(str(out_path))
        assert not out_path.exists()

    def test_load_hidra_project_nxstress_get_diffraction_data_succeeds(
        self,
        peak_model: PeakFittingModel,
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
        tmp_path: Path,
    ) -> None:
        # Verifies the fix for the gap where an NXstress-loaded session left
        # PyRsCore's session registry empty -- get_diffraction_data (and therefore
        # any sub-run plotting) would otherwise raise immediately after a load.
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        n_subrun = len(ws.get_sub_runs())
        peak = minimal_PeakCollection(N_subrun=n_subrun)

        peak_model.hidra_workspace = ws

        peak_model.fit_result = FitResult(peakcollections=[peak], fitted=None, difference=None)
        peak_model._project_name = "test_project"

        out_path = tmp_path / "roundtrip.nxs"
        peak_model.save_fit_result(str(out_path))

        reloaded = PeakFittingModel(PyRsCore())
        reloaded.load_hidra_project(str(out_path))

        # Would raise (session not registered) before the register_hidra_workspace fix.
        diff_data_set = reloaded.get_diffraction_data(sub_run=1, mask=None)
        assert diff_data_set is not None


class TestPeakFittingModelSuffixRouting:
    def test_save_fit_result_h5_suffix_routes_through_hidraprojectfile(
        self,
        peak_model: PeakFittingModel,
        write_minimal_h5_project: Callable[..., Path],
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
        tmp_path: Path,
    ) -> None:
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        project_path = write_minimal_h5_project(ws, filename="source.h5", with_calibration=True)

        peak_model.load_hidra_project([str(project_path)])
        assert peak_model._curr_file_name == str(project_path)
        # The .h5 load path never populates fit_result -- unaffected by the new
        # .nxs branch above.
        assert peak_model.fit_result is None

        peak = minimal_PeakCollection(N_subrun=len(ws.get_sub_runs()))

        peak_model.fit_result = FitResult(peakcollections=[peak], fitted=None, difference=None)

        out_path = tmp_path / "saved.h5"
        peak_model.save_fit_result(str(out_path))
        assert out_path.exists()

    def test_load_hidra_project_h5_bare_string_loads(
        self,
        peak_model: PeakFittingModel,
        write_minimal_h5_project: Callable[..., Path],
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
    ) -> None:
        """A bare-string .h5 path behaves like a one-element list (it used to be
        indexed character-by-character, loading "/" as the project file)."""
        # Arrange
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        project_path = str(write_minimal_h5_project(ws, filename="source.h5", with_calibration=True))

        # Act
        loaded = peak_model.load_hidra_project(project_path)

        # Assert
        assert len(loaded.get_sub_runs()) == len(ws.get_sub_runs())
        assert peak_model._curr_file_name == project_path

    def test_save_fit_result_empty_name_updates_in_place(
        self,
        peak_model: PeakFittingModel,
        write_minimal_h5_project: Callable[..., Path],
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
    ) -> None:
        """An empty name updates the loaded file, as documented; it used to try to copy the file to ""."""
        # Arrange
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        project_path = write_minimal_h5_project(ws, filename="source.h5", with_calibration=True)
        peak_model.load_hidra_project([str(project_path)])
        peak = minimal_PeakCollection(N_subrun=len(ws.get_sub_runs()))
        peak_model.fit_result = FitResult(peakcollections=[peak], fitted=None, difference=None)

        # Act
        peak_model.save_fit_result("")

        # Assert
        project = HidraProjectFile(str(project_path), mode=HidraProjectFileMode.READONLY)
        try:
            assert project.read_peak_tags() == [peak.peak_tag]
        finally:
            project.close()

    def test_save_without_calibration_record_raises(
        self,
        peak_model: PeakFittingModel,
        write_minimal_h5_project: Callable[..., Path],
        minimal_HidraWorkspace: Callable[..., HidraWorkspace],
        minimal_PeakCollection: Callable[..., PeakCollection],
        tmp_path: Path,
    ) -> None:
        """A file carrying no calibration record is not saved into, nor copied (#1141)"""
        # Arrange
        ws = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True, with_masks=True)
        project_path = write_minimal_h5_project(ws, filename="source.h5")
        peak_model.load_hidra_project([str(project_path)])
        peak = minimal_PeakCollection(N_subrun=len(ws.get_sub_runs()))
        peak_model.fit_result = FitResult(peakcollections=[peak], fitted=None, difference=None)
        out_path = tmp_path / "saved.h5"

        # Act / Assert
        with pytest.raises(RuntimeError, match="has no applied calibration"):
            peak_model.save_fit_result(str(out_path))
        assert not out_path.exists()


@pytest.mark.parametrize("mrot, name", [(0.0, "Si511"), (-20.0, "Si422")], ids=["Si511", "Si422"])
def test_export_csv_header_names_the_monochromator(tmp_path, mrot, name):
    """The CSV header holds the nominal wavelength as a number and the setting's own name (#1163 review: a
    MonoSetting's value is no longer its wavelength, and Si511 is no longer named Si333)"""
    # Arrange
    workspace = HidraWorkspace("ws")
    workspace.set_sample_log("mrot", np.array([1]), np.array([mrot]))
    peak_fit_model = PeakFittingModel(peak_fit_core=MagicMock())
    peak_fit_model.hidra_workspace = workspace
    peak_fit_model.fit_result = MagicMock(peakcollections=[])
    csv_file = tmp_path / "summary.csv"

    # Act
    peak_fit_model.export_csv(str(csv_file))

    # Assert
    header = csv_file.read_text().splitlines()
    assert f"# Monochromator Setting = {name}" in header
    assert f"# Monochromator wavelength = {float(MonoSetting[name])}" in header
