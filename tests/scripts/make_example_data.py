"""
Rebuild the tutorial project files `example/HB2B_{2246,2247,2251}.h5` from their raw runs.

The committed files record no calibration, so stress/strain analysis refuses them (#1141, #1148). This script converts
each raw run with today's code, reduces it with the Si331 calibration of 2021-07-01 (a week before the runs) and fits
the peaks. The detector mask is copied from the file being replaced. The d-reference of `peak0` is not measured: it
comes from a force balance over the bar's cross-section (docs/user/source/example/example.rst).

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
from pyrs.peaks.peak_collection import PeakCollection  # type: ignore
from pyrs.peaks import FitEngineFactory  # type: ignore
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode, save_project_file  # type: ignore

EXAMPLE = Path("example")
CALIBRATION = EXAMPLE / "HB2B_Si331_2021-07-01T00-28.json"
NUM_BINS = 720
# 2theta fit windows in degrees: peak0 is the tutorial's (docs/user/source/example/example.rst)
WINDOWS = {"peak0": (87.0, 92.5), "peak1": (92.5, 97.0)}
RUNS = (2246, 2247, 2251)  # directions 11, 22, 33
PEAKS = {2246: ("peak0", "peak1"), 2247: ("peak0",), 2251: ("peak0",)}
POISSON_RATIO = 0.3


def rebuild(run: int, *, raw_folder: Path, output_folder: Path) -> tuple[Path, dict[str, PeakCollection]]:
    """Convert, reduce and peak-fit one run.

    Args:
        run: Run number.
        raw_folder: Folder holding `HB2B_<run>.nxs.h5`.
        output_folder: Folder to write `HB2B_<run>.h5` into.

    Returns:
        The project file written, without its peaks, and the fitted peaks by tag.
    """
    with h5py.File(EXAMPLE / f"HB2B_{run}.h5", "r") as old:
        mask = old["mask/detector/_DEFAULT_"][()]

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

    # reduction's save writes no instrument geometry (DD-38)
    setup = HidraSetup(workspace.get_instrument_setup())
    save_project_file(output, lambda project: project.write_instrument_geometry(setup), update_from=output)
    fit_workspace = HidraWorkspace(f"HB2B_{run}")
    with HidraProjectFile(str(output), HidraProjectFileMode.READONLY) as project:
        fit_workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=True)
    engine = FitEngineFactory.getInstance(
        fit_workspace, "PseudoVoigt", "Linear", wavelength=fit_workspace.get_wavelength(True, True)
    )
    peaks = {tag: engine.fit_peaks(tag, *WINDOWS[tag]).peakcollections[0] for tag in PEAKS[run]}
    return output, peaks


def force_balance_d0(fits: list[PeakCollection]) -> float:
    """The d0 at which the longitudinal stress averages to zero over the measured cross-section.

    The points are an equally spaced grid, so every point carries the same area.

    Args:
        fits: The fitted `peak0` of directions 11, 22 and 33.

    Returns:
        d0 in angstrom.

    Raises:
        ValueError: If a direction has a peak with no finite d-spacing.
    """
    means = [float(np.mean(peaks.get_dspacing_center()[0])) for peaks in fits]
    if not np.all(np.isfinite(means)):
        raise ValueError(f"a peak0 fit has no finite d-spacing, got mean d-spacings {means}")
    d11, d22, d33 = means
    return float(((1.0 - POISSON_RATIO) * d11 + POISSON_RATIO * (d22 + d33)) / (1.0 + POISSON_RATIO))


def write_peaks(path: Path, *, peaks: dict[str, PeakCollection], d0: float) -> None:
    """Write the fitted peaks, with `d0` as the d-reference of `peak0`.

    The d-reference is set before the first write: a peak read back from a file cannot be written over itself (DD-41).
    """
    peaks["peak0"].set_d_reference(d0)

    def write(project: HidraProjectFile) -> None:
        for collection in peaks.values():
            project.write_peak_parameters(collection)

    save_project_file(path, write, update_from=path)


def main() -> None:
    """Rebuild the three tutorial files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("raw_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    args = parser.parse_args()
    built = [rebuild(run, raw_folder=args.raw_folder, output_folder=args.output_folder) for run in RUNS]
    d0 = force_balance_d0([peaks["peak0"] for _, peaks in built])
    for path, peaks in built:
        write_peaks(path, peaks=peaks, d0=d0)
        print(path)
    print(f"d0 from the force balance: {d0:.6f} angstrom")


if __name__ == "__main__":
    main()
