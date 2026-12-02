"""
Shared fixture for persisting a synthetic `HidraWorkspace` to a real `.h5` file.

Consumers live in more than one tier (`tests/integration/`, `tests/ui/`), so the
fixture lives here rather than in any one directory's `conftest.py`; each tier's
`conftest.py` re-exports it.

Typical use:

1. Build a workspace with the `minimal_HidraWorkspace` factory fixture.
2. Persist it with `write_minimal_h5_project(ws)`, opting into instrument
   geometry and/or masks as the component under test requires.
3. Point the code under test at the returned path.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pytest

from pyrs.core.calibration import nominal_calibration, reduction_l2, run_monosetting
from pyrs.core.peak_profile_utility import get_parameter_dtype
from pyrs.core.instrument_geometry import HidraSetup
from pyrs.core.workspaces import HidraWorkspace
from pyrs.dataobjects import HidraConstants  # type: ignore
from pyrs.peaks.peak_collection import PeakCollection
from pyrs.projectfile.file_object import HidraProjectFile, HidraProjectFileMode
from pyrs.utilities.convertdatatypes import to_text
from tests.util.peak_collection_helpers import SEED
from tests.util.workspace_helpers import make_minimal_HidraWorkspace


@pytest.fixture
def write_minimal_h5_project(tmp_path: Path) -> Callable[..., Path]:
    """Persist a synthetic in-memory `HidraWorkspace` to a real `.h5`
    `HidraProjectFile` on disk under `tmp_path`.

    `PeakFittingModel.save_fit_result` and `TextureFittingModel.save_fit_result`
    both copy an existing project file and patch peak parameters into the copy for
    their `.h5` branch, so exercising that branch (as opposed to the NXstress
    branch, which writes fresh with no existing file) requires a real file on disk
    to start from.

    Returns:
        A factory `(ws, filename=..., with_instrument=..., with_masks=...) -> Path`.

    Example:
        >>> path = write_minimal_h5_project(ws, with_instrument=True, with_masks=True)
    """

    def _init(
        ws: HidraWorkspace,
        filename: str = "project.h5",
        *,
        with_instrument: bool = False,
        with_masks: bool = False,
        with_calibration: bool = False,
    ) -> Path:
        """Write `ws` to `tmp_path / filename`.

        Args:
            ws: Workspace to persist, e.g. from `minimal_HidraWorkspace`.
            filename: Name of the file to create under `tmp_path`.
            with_instrument: Also write instrument geometry and wavelength.
                `CombineRunsModel.combine_project_files()` reads these back from
                disk, and NXstress requires a real geometry to write at all -- a
                bare `save_experimental_data()`/`save_reduced_diffraction_data()`
                round trip leaves geometry as None.
            with_masks: Also write the workspace's default mask. NXstress's own
                default-mask fallback, used when no default mask is present, has
                an unrelated pre-existing shape bug (found during spec 02);
                writing a real default mask avoids hitting it.
            with_calibration: Also record the nominal calibration, at the workspace's distance and monochromator,
                as a file reduced since #1141 carries it. Saving fit results into a file, or exporting it, needs
                one (#1141); the data are synthetic, so the record claims nothing about real data.

        Returns:
            Path to the file written.

        Raises:
            ValueError: If a flag is set but `ws` carries no such data.
        """
        if with_instrument and ws.get_instrument_setup() is None:
            raise ValueError(
                "with_instrument=True requires a workspace carrying instrument geometry; "
                "build it with minimal_HidraWorkspace(with_instrument=True)"
            )
        if with_masks and ws.get_detector_mask(is_default=True) is None:
            raise ValueError(
                "with_masks=True requires a workspace carrying a default mask; "
                "build it with minimal_HidraWorkspace(with_masks=True)"
            )

        file_path = tmp_path / filename
        project = HidraProjectFile(str(file_path), mode=HidraProjectFileMode.OVERWRITE)
        # `sub_runs=None` exports all sub-runs -- passing `ws.get_sub_runs()` (a
        # `SubRuns` instance) directly breaks `save_reduced_diffraction_data`'s
        # internal `sub_runs_array - 1` indexing, which assumes a plain ndarray.
        ws.save_experimental_data(project, sub_runs=None, ignore_raw_counts=True)
        ws.save_reduced_diffraction_data(project, sub_runs=None)

        if with_instrument:
            project.write_instrument_geometry(HidraSetup(ws.get_instrument_setup()))
            project.write_wavelength(ws.get_wavelength(True, False))
        if with_masks:
            project.write_mask_detector_array(HidraConstants.DEFAULT_MASK, ws.get_detector_mask(is_default=True))
        if with_calibration:
            sub_runs = ws.get_sub_runs()
            applied = nominal_calibration(run_monosetting(ws, sub_runs), l2=reduction_l2(ws, sub_runs))
            # both records, as a reduction writes them: the descriptive one says no calibration file was applied
            project.write_reduction_provenance(applied_calibration={"source": "none"}, applied=applied)

        project.save()
        project.close()
        return file_path

    return _init


# a synthetic PseudoVoigt peak near 90 degrees: with the wavelength below its d-spacing is about 1.09 angstrom, so a
# d-reference of 1.0 (the historic files' placeholder) gives a finite, non-zero strain at every point
_PEAK_CENTRE = 90.0
_WAVELENGTH = 1.54


def write_strain_project(
    file_path: Path,
    *,
    positions_from: str,
    peak_tags: Mapping[str, float],
    seed: int = SEED,
) -> Path:
    """Write a project file for stress/strain tests: real sample positions, synthetic peaks, a calibration record.

    The historic test project files were reduced before #1053 and record no calibration, so stress/strain analysis
    refuses them (#1141). Tests that only need their *structure* use this instead. It copies, from `positions_from`,
    the sub-runs, the sample positions (`vx`, `vy`, `vz`) and the run number: motor logs, which no calibration
    changes, so every count, bin and point match derived from them stays the same. The peaks are synthetic (centres
    near 90 degrees, small non-zero errors), so no test may assert a value derived from them, and the file records
    the nominal calibration: the data are synthetic, so the record claims nothing about real data.

    Args:
        file_path: The project file to write.
        positions_from: A historic project file whose sub-runs, positions and run number are copied.
        peak_tags: Each peak tag to write, with its d-reference.
        seed: Seeds the synthetic peak values.

    Returns:
        `file_path`.

    Example:
        >>> write_strain_project(tmp_path / "HB2B_1320.h5", positions_from="tests/data/HB2B_1320.h5",
        ...                      peak_tags={"peak0": 1.0})
    """
    with h5py.File(positions_from, "r") as source:
        logs = source["raw data/logs"]
        sub_runs = np.asarray(logs["sub-runs"][()], dtype=int)
        positions = {name: np.asarray(logs[name][()], dtype=float) for name in ("vx", "vy", "vz")}
        run_number = int(to_text(logs["run_number"][()][0]))

    workspace = make_minimal_HidraWorkspace(sub_runs=sub_runs, name=file_path.stem, with_instrument=True)
    for name, values in positions.items():
        workspace.set_sample_log(name, sub_runs, values)
    workspace.set_sample_log("run_number", sub_runs, np.full(sub_runs.size, run_number))

    project = HidraProjectFile(str(file_path), mode=HidraProjectFileMode.OVERWRITE)
    workspace.save_experimental_data(project, sub_runs=None, ignore_raw_counts=True)
    workspace.save_reduced_diffraction_data(project, sub_runs=None)
    project.write_instrument_geometry(HidraSetup(workspace.get_instrument_setup()))
    project.write_wavelength(_WAVELENGTH)
    applied = nominal_calibration(run_monosetting(workspace, sub_runs), l2=reduction_l2(workspace, sub_runs))
    project.write_reduction_provenance(applied_calibration={"source": "none"}, applied=applied)
    rng = np.random.default_rng(seed)
    for tag, d_reference in peak_tags.items():
        peaks = PeakCollection(
            tag,
            "PseudoVoigt",
            "Linear",
            wavelength=_WAVELENGTH,
            d_reference=d_reference,
            projectfilename=str(file_path),
            runnumber=run_number,
        )
        dtypes = dict(get_parameter_dtype("PseudoVoigt", "Linear"))
        values = np.zeros(sub_runs.size, list(dtypes.items()))
        errors = np.zeros(sub_runs.size, list(dtypes.items()))
        for name in dtypes:
            values[name] = {
                "Height": 500.0,
                "Intensity": 500.0,
                "PeakCentre": _PEAK_CENTRE,
                "FWHM": 0.5,
                "Sigma": 0.2,
                "Mixing": 0.5,
                "A0": 10.0,
                "A1": 0.01,
            }[name] * rng.uniform(0.99, 1.01, sub_runs.size)
            errors[name] = np.abs(values[name]) * 0.01
        peaks.set_peak_fitting_values(sub_runs, values, errors, np.ones(sub_runs.size))
        project.write_peak_parameters(peaks)
    project.save()
    project.close()
    return file_path
