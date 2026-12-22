"""
Rebuild the tutorial project files `example/HB2B_{2246,2247,2251}.h5` from their raw runs.

The committed files record no calibration, so stress/strain analysis refuses them (#1141, #1148). This script converts
each raw run with today's code, reduces it with the Si331 calibration of 2021-07-01 (a week before the runs) and fits
the peaks the old files held. The detector mask and each peak's d-reference are copied from the file being replaced,
so run it on the old files (restore them with git before running it again).

The raw runs are too large to commit. They are `/HFIR/HB2B/IPTS-27771/nexus/HB2B_<run>.nxs.h5`.

Run from the repository root (never collected by pytest)::

    pixi run python tests/scripts/make_example_data.py <folder with the raw runs> <output folder>
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from pyrs.core.instrument_geometry import HidraSetup
from pyrs.core.nexus_conversion import NeXusConvertingApp
from pyrs.core.powder_pattern import ReductionApp
from pyrs.core.workspaces import HidraWorkspace
from pyrs.peaks import FitEngineFactory  # type: ignore
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore

EXAMPLE = Path("example")
CALIBRATION = EXAMPLE / "HB2B_Si331_2021-07-01T00-28.json"
NUM_BINS = 720
# 2theta fit windows in degrees: peak0 is the tutorial's (docs/user/source/example/example.rst)
WINDOWS = {"peak0": (87.0, 92.5), "peak1": (92.5, 97.0)}
RUNS = (2246, 2247, 2251)


def rebuild(run: int, *, raw_folder: Path, output_folder: Path) -> Path:
    """Convert, reduce and peak-fit one run.

    Args:
        run: Run number.
        raw_folder: Folder holding `HB2B_<run>.nxs.h5`.
        output_folder: Folder to write `HB2B_<run>.h5` into.

    Returns:
        The project file written.
    """
    with h5py.File(EXAMPLE / f"HB2B_{run}.h5", "r") as old:
        mask = old["mask/detector/_DEFAULT_"][()]
        d_references = {tag: old[f"peaks/{tag}/d reference"][()][0] for tag in old["peaks"]}

    workspace = NeXusConvertingApp(str(raw_folder / f"HB2B_{run}.nxs.h5"), None).convert()
    sub_runs = np.asarray(workspace.get_sub_runs())
    # name the raw run by its archive path, not by wherever this copy happens to be
    archive = f"/HFIR/HB2B/IPTS-27771/nexus/HB2B_{run}.nxs.h5"
    workspace.set_sample_log("Filename", sub_runs, np.array([archive.encode("utf-8")] * len(sub_runs)))

    reducer = ReductionApp()
    reducer.load_hidra_workspace(workspace)
    reducer.reduce_data(
        sub_runs=None, instrument_file=None, calibration_file=str(CALIBRATION), mask=mask, num_bins=NUM_BINS
    )
    output = output_folder / f"HB2B_{run}.h5"
    reducer.save_diffraction_data(str(output))

    project = HidraProjectFile(str(output), HidraProjectFileMode.READWRITE)
    # reduction's save writes no instrument geometry (DD-38)
    project.write_instrument_geometry(HidraSetup(workspace.get_instrument_setup()))
    fit_workspace = HidraWorkspace(f"HB2B_{run}")
    fit_workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=True)
    engine = FitEngineFactory.getInstance(
        fit_workspace, "PseudoVoigt", "Linear", wavelength=fit_workspace.get_wavelength(True, True)
    )
    for tag, d_reference in d_references.items():
        peaks = engine.fit_peaks(tag, *WINDOWS[tag]).peakcollections[0]
        if np.isfinite(d_reference):
            peaks.set_d_reference(d_reference)
        project.write_peak_parameters(peaks)
    project.save(verbose=False)
    project.close()
    return output


def main() -> None:
    """Rebuild the three tutorial files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("raw_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    args = parser.parse_args()
    for run in RUNS:
        print(rebuild(run, raw_folder=args.raw_folder, output_folder=args.output_folder))


if __name__ == "__main__":
    main()
