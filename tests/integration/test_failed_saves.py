"""A save that fails part-way leaves the user's files as they were, for each tool that writes a project file
(#1163 review). The reduction's and CombineRuns' saves have theirs beside their other tests."""

import os

import pytest

from pyrs.core.nexus_conversion import NeXusConvertingApp
from pyrs.core.pyrscore import PyRsCore
from pyrs.interface.peak_fitting.peak_fitting_model import PeakFittingModel
from pyrs.interface.texture_fitting.texture_fitting_model import TextureFittingModel
from pyrs.peaks.peak_fit_engine import FitResult
from pyrs.projectfile import HidraProjectFile  # type: ignore

pytestmark = pytest.mark.integration


def _fail_after(monkeypatch, method: str) -> None:
    """Make `HidraProjectFile.method` raise once it has written."""
    write = getattr(HidraProjectFile, method)

    def fails(self, *args, **kwargs):
        write(self, *args, **kwargs)
        raise OSError("injected failure")

    monkeypatch.setattr(HidraProjectFile, method, fails)


@pytest.fixture
def project(write_minimal_h5_project, minimal_HidraWorkspace):
    """A saved project file with a calibration record, in a folder of its own."""
    workspace = minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True)
    return write_minimal_h5_project(workspace, filename="source.h5", with_calibration=True)


@pytest.fixture
def fit_result(minimal_PeakCollection):
    return FitResult(peakcollections=[minimal_PeakCollection(N_subrun=3)], fitted=None, difference=None)


def _save_peak_fit(project, fit_result, name):
    model = PeakFittingModel(PyRsCore())
    model.load_hidra_project(str(project))
    model.fit_result = fit_result
    model.save_fit_result(name)


def _save_texture_fit(project, fit_result, name):
    model = TextureFittingModel(None)
    model.load_hidra_project_file(str(project))
    model.save_fit_result(name, fit_result=fit_result)


@pytest.mark.parametrize("name", ["", "copy.h5"], ids=["update", "save-as"])
@pytest.mark.parametrize("save", [_save_peak_fit, _save_texture_fit], ids=["peak", "texture"])
def test_failed_fit_save_keeps_the_loaded_file(project, fit_result, monkeypatch, save, name):
    """Both tools can save into the file the user loaded, which may be the only copy of the reduction"""
    # Arrange
    content, files = project.read_bytes(), sorted(os.listdir(project.parent))
    _fail_after(monkeypatch, "write_peak_parameters")

    # Act
    with pytest.raises(OSError, match="injected failure"):
        save(project, fit_result, str(project.parent / name) if name else "")

    # Assert
    assert project.read_bytes() == content
    assert sorted(os.listdir(project.parent)) == files


def test_failed_conversion_save_keeps_the_file(project, minimal_HidraWorkspace, monkeypatch):
    # Arrange
    content, files = project.read_bytes(), sorted(os.listdir(project.parent))
    converter = NeXusConvertingApp("tests/data/HB2B_1017.nxs.h5", None)
    monkeypatch.setattr(
        converter, "_hidra_workspace", minimal_HidraWorkspace(sub_runs=[1, 2, 3], with_instrument=True)
    )
    _fail_after(monkeypatch, "write_instrument_geometry")

    # Act
    with pytest.raises(OSError, match="injected failure"):
        converter.save(str(project))

    # Assert
    assert project.read_bytes() == content
    assert sorted(os.listdir(project.parent)) == files
