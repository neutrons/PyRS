"""
Read the raw contents of a reduced HB-2B (pyRS) project file: every log, the 2theta rows, the spectra, the wavelength.

The file is read through ``pyrs.projectfile.HidraProjectFile``, so its rules are PyRS's (``SampleLogs``): every log
holds one value per sub-run, the sub-runs increase, and text logs are UTF-8. A file that breaks a rule cannot be
read, and the ValueError names it. The names come from ``HidraConstants``.

Typical workflow:

1. Read the file with :func:`read_run_file`.
2. Take the logs by name (``CHI_LOG``, ...) from :attr:`RunFile.logs`. ``runs.read_run`` does this.

Example:
    >>> f = read_run_file("HB2B_1234.h5")  # doctest: +SKIP
    >>> f.logs[CHI_LOG][:3]  # doctest: +SKIP
    array([0., 0., 0.])
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pyrs.dataobjects.constants import HidraConstants
from pyrs.projectfile.file_object import HidraProjectFile

from .types import FloatArray

__all__ = [
    "ARM_TWO_THETA_LOG",
    "CHI_LOG",
    "DURATION_LOG",
    "LOGS_PATH",
    "OMEGA_LOG",
    "PHI_LOG",
    "POSITION_KEYS",
    "REDUCED_2THETA_PATH",
    "REDUCED_MAIN_PATH",
    "RunFile",
    "SLIT_X_LOG",
    "SLIT_Y_LOG",
    "SUB_RUNS_LOG",
    "WAVELENGTH_PATH",
    "read_run_file",
    "unreadable",
]

# Paths and log names in a reduced (pyRS) project file, from HidraConstants.
LOGS_PATH = f"{HidraConstants.RAW_DATA}/{HidraConstants.SAMPLE_LOGS}"
REDUCED_MAIN_PATH = f"{HidraConstants.REDUCED_DATA}/{HidraConstants.REDUCED_MAIN}"
REDUCED_2THETA_PATH = f"{HidraConstants.REDUCED_DATA}/{HidraConstants.TWO_THETA}"
WAVELENGTH_PATH = f"{HidraConstants.INSTRUMENT}/{HidraConstants.MONO}/{HidraConstants.WAVELENGTH}"
DURATION_LOG = HidraConstants.SUB_RUN_DURATION
SUB_RUNS_LOG = HidraConstants.SUB_RUNS
POSITION_KEYS = tuple(HidraConstants.SAMPLE_COORDINATE_NAMES)  # optional logs: the gauge position in the sample frame
CHI_LOG = HidraConstants.CHI
PHI_LOG = HidraConstants.PHI
OMEGA_LOG = HidraConstants.OMEGA
ARM_TWO_THETA_LOG = HidraConstants.ARM_TWO_THETA
SLIT_X_LOG = HidraConstants.INCIDENT_SLIT_X_GAP
SLIT_Y_LOG = HidraConstants.INCIDENT_SLIT_Y_GAP


@dataclass(frozen=True, kw_only=True)
class RunFile:
    """
    The raw contents of a reduced project file.

    Attributes:
        logs: Every log by name, one value (or row) per sub-run, the sub-runs included. Text logs are ``str``.
        two_theta: The 2theta rows (deg): one row, or one per sub-run.
        main: The reduced spectra, one row per sub-run.
        wavelengths: The wavelengths stored (A). A good file holds one. Empty when the dataset is empty, NaN when
            the file has none.
    """

    logs: Mapping[str, npt.NDArray[Any]]
    two_theta: npt.NDArray[Any]
    main: npt.NDArray[Any]
    wavelengths: FloatArray


def unreadable(path: Path, detail: object) -> ValueError:
    """The error for a file that cannot be read as a reduced project file, naming the file."""
    return ValueError(f"{path.name} cannot be read as a reduced HB-2B (pyRS) file: {detail}")


def read_run_file(path: str | Path) -> RunFile:
    """
    Read every log, the 2theta rows, the spectra and the wavelength of a reduced project file.

    Args:
        path: The ``HB2B_<run>.h5`` file.

    Returns:
        The contents, unchecked beyond the file's own rules (see the module docstring).

    Raises:
        ValueError: If the file has no sub-runs, or HidraProjectFile cannot read it: it is not HDF5, a group is
            missing, a dataset is a group, a log has another length than the sub-runs, the sub-runs do not increase,
            a text log is not UTF-8, or it holds more than one wavelength. The message names the file.
    """
    path = Path(path)
    logs: dict[str, npt.NDArray[Any]] = {}
    try:
        with HidraProjectFile(path) as f:
            n_sub = len(f.read_sub_runs())
            if n_sub:
                sample_logs = f.read_sample_logs()
                logs = {name: np.asarray(sample_logs[name]) for name in sample_logs.keys()}
                logs[SUB_RUNS_LOG] = np.asarray(sample_logs[SUB_RUNS_LOG])
                two_theta = np.asarray(f.read_diffraction_2theta_array())
                main = np.asarray(f.read_diffraction_intensity_vector(None, None))
                lam = f.read_wavelengths()
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:  # ValueError covers UnicodeDecodeError
        raise unreadable(path, exc) from exc
    if not n_sub:
        raise ValueError(f"{path.name} has no sub-runs")
    try:
        wavelengths = np.asarray(lam, float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise unreadable(path, f"the wavelength is not a number ({exc})") from exc
    return RunFile(logs=logs, two_theta=two_theta, main=main, wavelengths=wavelengths)
