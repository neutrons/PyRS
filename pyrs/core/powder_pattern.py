from pyrs.core import reduction_manager
from pyrs.core import mask_util
from pyrs.core.instrument_geometry import HidraSetup
from pyrs.core.calibration import AppliedCalibration, reduction_l2, run_monosetting
from pyrs.core.calibration_source import CalibrationSource
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore
from pyrs.utilities import calibration_file_io
from matplotlib import pyplot as plt
from mantid.kernel import Logger
import hashlib
import numpy as np


def _describe_extra_mask(mask, named_vector=None):
    """The mask reduce_data applies on top of the default one, for the reduced file's record (#1068): its
    name (if named), how many pixels it masks, and the SHA-256 of which pixels it keeps, so that two masks
    of the same name or size but different pixels differ; never the array itself.

    Args:
        mask: ``reduce_data``'s ``mask``: None, a mask name, or a mask array (1 keep, 0 mask).
        named_vector: the array a mask name refers to.
    """
    if mask is None:
        return None
    vector = np.asarray(named_vector if isinstance(mask, str) else mask)
    described = {"name": mask} if isinstance(mask, str) else {"array": "supplied by the caller"}
    described["pixels_masked"] = int(np.count_nonzero(vector == 0))
    described["sha256"] = hashlib.sha256((vector != 0).astype(np.uint8).tobytes()).hexdigest()
    return described


def _mask_detectors(counts_vec, mask_file=None):
    # ignoring returns two_theta and note
    mask_vec, _, _ = mask_util.load_pyrs_mask(mask_file)
    if counts_vec.shape != mask_vec.shape:
        raise RuntimeError("Counts vector and mask vector has different shpae")

    masked_counts_vec = counts_vec * mask_vec

    return masked_counts_vec


class ReductionApp:
    """
    Data reduction application
    """

    def __init__(self):
        """
        initialization
        """
        self._reduction_manager = reduction_manager.HB2BReductionManager()
        self._hydra_ws = None  # HidraWorkspace used for reduction

        # initialize reduction session with a general name (single session script)
        self._session = "GeneralHB2BReduction"
        self._sub_runs = None

        # provenance of the most recent reduce_data() call, written out by save_diffraction_data()
        self._van_file = None
        self._instrument = None  # HidraSetup: the instrument and the calibration reduce_data applied (#1053)
        self._reduction_settings = None  # the binning and extra mask reduce_data used (#1068)
        # the record reduce_data set on the workspace: a save refuses a workspace that another reducer has since
        # re-reduced, whose record no longer matches this reducer's sub-runs, vanadium and settings (#1163 review)
        self._applied = None

        return

    def get_diffraction_data(self, sub_run, mask_id=None):
        """Get 2theta diffraction data

        Parameters
        ----------
        sub_run : int
            sub run number

        Returns
        -------
        ~numpy.ndarray, ~numpy.ndarray

        """
        vec_x, vec_y, vec_error = self._reduction_manager.get_reduced_diffraction_data(self._session, sub_run, mask_id)

        return vec_x, vec_y, vec_error

    def get_raw_counts(self, sub_run, mask_id=None):
        """Get raw diffraction data

        Parameters
        ----------
        sub_run : int
            sub run number

        Returns
        -------
        ~numpy.ndarray, ~numpy.ndarray

        """

        return self._hydra_ws._raw_counts[sub_run]

    def get_sub_runs(self):
        return self._reduction_manager.get_sub_runs(self._session)

    def get_reduced_sub_runs(self):
        return self._sub_runs

    def load_hidra_workspace(self, hd_workspace):
        """Load a HidraWorkspace

        Parameters
        ----------
        hd_workspace : pyrs.core.workspaces.HidraWorkspace
            HidraWorkspace containing raw counts

        Returns
        -------

        """
        # set the workspace to self
        self._hydra_ws = hd_workspace
        # set workspace to reduction manager
        self._reduction_manager.init_session(self._session, self._hydra_ws)

    def reduce_data(
        self,
        sub_runs,
        instrument_file,
        calibration_file,
        mask,
        mask_id=None,
        van_file=None,
        num_bins=720,
        eta_step=None,
        eta_min=-8.2,
        eta_max=8.2,
        min_2theta=None,
        max_2theta=None,
        delta_2theta=None,
    ):
        """Reduce data from HidraWorkspace

        Parameters
        ----------
        sub_runs : List or numpy.ndarray or None
            sub run numbers to reduce
        instrument_file
        calibration_file : str or None
            path of calibration file (optionally)
        mask : str or numpy.ndarray or None
            Mask name or mask (value) array.  None for no mask
        mask_id : str or None
            ID for mask.  If mask ID is None and if default universal mask exists, the default will be
            applied to all data
        van_file : str or None
            HiDRA project file containing vanadium counts or event NeXus file
        num_bins : int
            number of bins
        eta_step : float
            angular step size for out-of-plane reduction
        eta_min : float
            min angle for out-of-plane reduction
        eta_max : float
            max angle for out-of-plane reduction
        min_2theta : float or None
            min 2theta
        max_2theta : float or None
            max 2theta
        delta_2theta : float or None
            2theta increment in the reduced diffraction data

        Returns
        -------

        """
        # what a save writes beside the data (sub-runs, vanadium, instrument, settings) is kept as locals and stored
        # only once the reduction succeeds: a failed reduction leaves the previous one's whole description (#1163)
        # Check inputs
        if (sub_runs is None) or (len(sub_runs) == 0):  # None or empty list
            reduced_sub_runs = self._hydra_ws.get_sub_runs()
        else:
            # sort array to make sure the sub-run data are written into project files in increasing order
            reduced_sub_runs = sorted(sub_runs)

        # instrument file
        if instrument_file is not None:
            print("instrument file: {}".format(instrument_file))
            # TODO - #84 - Implement

        # calibration file - WARNING the access to the calibration is radically different
        # depending on the value of this thing that is named like it is a bool
        if self._hydra_ws.get_detector_shift() is not None:
            geometry_calibration = True
        else:
            geometry_calibration = False

        if calibration_file is not None:
            # a JSON or NeXus calibration file (#1054); the ASCII geometry format was never readable (#1051)
            calibration_file_io.calibration_format(calibration_file)

        # the instrument holds the calibration it applies; the project file is written from it (#1053)
        instrument = HidraSetup(self._hydra_ws.get_instrument_setup())
        if calibration_file is not None:
            instrument.load_calibration_file(calibration_file)
            calibration_file_io.check_calibration_status(instrument.calibration_status)
            geometry_calibration = instrument.geometry_shift
        elif geometry_calibration is True:
            instrument.use_workspace_calibration(self._hydra_ws, reduced_sub_runs)
        # END-IF
        instrument.set_mask_record(self._hydra_ws.get_detector_mask_source())
        # built (and so checked) before anything changes the workspace, its wavelength included: a calibration that
        # cannot be stated leaves the workspace as it was (#1141)
        applied = AppliedCalibration.from_instrument(
            instrument,
            l2=reduction_l2(self._hydra_ws, reduced_sub_runs),
            mono=run_monosetting(self._hydra_ws, reduced_sub_runs),
        )
        # Vanadium (loading it does not change the workspace)
        if van_file is not None:
            # vanadium file is given
            van_array = self._reduction_manager.load_vanadium(van_file)

        else:
            # no vanadium
            van_array = None

        # from here the workspace changes; a reduction that fails part-way must leave its data with no calibration
        # record rather than the earlier one (#1141)
        self._hydra_ws.clear_applied_calibration()
        if calibration_file is not None:
            self._hydra_ws.set_wavelength(instrument.get_wavelength(None), True)
        elif instrument.calibration_source is CalibrationSource.NONE:
            # a re-reduction without a calibration file must not keep an earlier file's wavelength (#1163 review)
            self._hydra_ws.set_nominal_wavelength(applied.wavelength)

        self._reduction_manager.reduce_diffraction_data(
            self._session,
            apply_calibrated_geometry=geometry_calibration,
            min_2theta=min_2theta,
            max_2theta=max_2theta,
            num_bins=num_bins,
            sub_run_list=reduced_sub_runs,
            delta_2theta=delta_2theta,
            mask=mask,
            mask_id=mask_id,
            vanadium_counts=van_array,
            eta_step=eta_step,
            eta_min=eta_min,
            eta_max=eta_max,
        )

        # recorded once the reduction succeeded; None for a 2theta limit or step: computed for each
        # sub-run (the bins are saved with the data)
        extra_mask = (
            None if mask is None or not isinstance(mask, str) else self._reduction_manager.get_mask_vector(mask)
        )
        self._reduction_settings = {
            "num_bins": num_bins,
            "min_2theta": min_2theta,
            "max_2theta": max_2theta,
            "delta_2theta": delta_2theta,
            "eta_step": eta_step,
            "eta_min": eta_min,
            "eta_max": eta_max,
            "mask_id": mask_id,
            "extra_mask": _describe_extra_mask(mask, extra_mask),
        }
        self._sub_runs = reduced_sub_runs
        self._van_file = van_file
        self._instrument = instrument
        self._hydra_ws.set_applied_calibration(applied)
        self._applied = applied

    def plot_reduced_data(self, sub_run_number=None):
        if sub_run_number is None:
            sub_runs = self._reduction_manager.get_sub_runs(self._session)
        else:
            sub_runs = [sub_run_number]

        for sub_run_i in sub_runs:
            vec_x, vec_y = self._reduction_manager.get_reduced_diffraction_data(self._session, sub_run_i)
            plt.plot(vec_x, vec_y)
        plt.show()

    def save_diffraction_data(
        self, output_file_name: str, *, append_mode: bool = False, ignore_raw_counts: bool = True
    ) -> None:
        """Save the reduced data to a project file: the result of a reduction, never its input.

        Reduction starts from a converted NeXus run (:meth:`load_hidra_workspace`); a project file is not reduced
        again, so there is no save back into the file a reduction read (user decision, #1163 review).

        Args:
            output_file_name: The project file to write.
            append_mode: Add to `output_file_name` if it exists (READWRITE) rather than overwrite it.
            ignore_raw_counts: Leave the raw detector counts out of a new file.

        Raises:
            RuntimeError: If `output_file_name` is empty, or the reduction's calibration cannot be recorded.
        """
        if not output_file_name:
            raise RuntimeError(f"save_diffraction_data needs an output project file name, got {output_file_name!r}")
        file_name = output_file_name
        mode = HidraProjectFileMode.READWRITE if append_mode else HidraProjectFileMode.OVERWRITE

        # both calibration records must be writable before the file is opened: a save that cannot record its
        # calibration fails and writes nothing (#1141)
        applied = self._hydra_ws.get_applied_calibration()
        if applied is not self._applied:
            raise RuntimeError(
                f"cannot save {file_name}: workspace {self._hydra_ws.name!r} holds data this reducer did not produce "
                "(another reduction has changed it since, or this reducer has not reduced it); reduce it again"
            )
        HidraProjectFile.check_reduction_provenance(instrument=self._instrument, applied=applied)
        written = self._hydra_ws.get_wavelength(False, False)
        if isinstance(written, (float, np.floating)) and float(written) != applied.wavelength:
            raise RuntimeError(
                f"cannot save {file_name}: the workspace's wavelength {float(written)} A differs from the "
                f"{applied.wavelength} A of the calibration its data were reduced with; reduce it again"
            )

        # Generate project file instance
        out_file = HidraProjectFile(file_name, mode)
        save_failed = False
        try:
            # If it is a new file, the sample logs and other information shall be exported too
            if mode == HidraProjectFileMode.OVERWRITE:
                self._hydra_ws.save_experimental_data(
                    out_file, sub_runs=self._sub_runs, ignore_raw_counts=ignore_raw_counts
                )

            # the reduced data first, their record last: a record must only ever describe the data beside it (#1141)
            try:
                self._hydra_ws.save_reduced_diffraction_data(out_file, sub_runs=self._sub_runs)

                # Calibrated wave length shall be written
                self._hydra_ws.save_wavelength(out_file)

                # Record which calibration and vanadium run (if any) produced this reduction
                out_file.write_reduction_provenance(
                    vanadium_run=self._van_file,
                    instrument=self._instrument,
                    reduction_settings=self._reduction_settings,
                    applied=applied,
                )
            except BaseException as save_err:  # also an interrupt (Ctrl-C) part-way through the writes
                save_failed = True
                # the file's reduced data may be partly rewritten, so an earlier record no longer describes them
                try:
                    out_file.clear_reduction_provenance()
                except Exception as clear_err:  # the save's own error is the one to raise
                    Logger("ReductionApp").error(
                        f"{file_name}: the save failed ({save_err!r}) and its calibration record could not be removed "
                        f"({clear_err!r}); do not use this file"
                    )
                raise
        except BaseException:
            save_failed = True
            raise
        finally:
            # also when a write fails, so the file is not left open for a retry; a failure to close must not hide
            # the save's own error
            try:
                out_file.close()
            except Exception as close_err:
                if not save_failed:
                    raise
                Logger("ReductionApp").error(
                    f"{file_name}: the failed save's file could not be closed ({close_err!r})"
                )
