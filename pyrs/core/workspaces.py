# Data manager
import logging
import numpy as np
from mantid.kernel import Logger
from pyrs.core.calibration import AppliedCalibration
from pyrs.dataobjects import HidraConstants, SampleLogs  # type: ignore
from pyrs.projectfile import HidraProjectFile  # type: ignore
from pyrs.utilities import checkdatatypes
from pyrs.utilities.convertdatatypes import to_int, to_text
from pyrs.utilities.restorable_property import restores
from typing import Any, List, Optional, Tuple

_logger = logging.getLogger(__name__)


class HidraWorkspace:
    """
    This workspace is the central data structure to manage all the raw and/or processed data.
    It provides
    - container for raw counts
    - container for reduced diffraction data
    - container for fitted peaks' parameters
    - container for instrument information
    """

    def __init__(self, name="hidradata"):
        """
        initialization
        """
        # workspace name
        self._name = name

        self._log = Logger(__name__)

        # raw counts
        self._raw_counts = dict()  # dict [sub-run] = count vector

        # wave length
        self._wave_length = None  # single wave length for all sub runs
        self._wave_length_dict = None
        self._wave_length_calibrated_dict = None

        # diffraction
        self._2theta_matrix = None  # ndarray.  shape = (m, ) m = number of 2theta
        self._diff_data_set = dict()  # [mask id] = ndarray: shape=(n, m), n: number of sub-run, m: number of of 2theta
        self._var_data_set = dict()  # [mask id] = ndarray: shape=(n, m), n: number of sub-run, m: number of of 2theta

        # instrument
        self._instrument_setup = None
        self._instrument_geometry_shift = None  # geometry shift: the request for the next reduction
        # the calibration applied to this workspace's reduced data (#1141): set by reduction or a project-file load
        self._applied_calibration: Optional[AppliedCalibration] = None
        # why combining files left the data without one: the files that broke it (#1163 review)
        self._calibration_mismatches: List[str] = []

        # sample logs
        self._sample_logs = SampleLogs()  # sample logs: [log name, sub run] = value

        # Name only, not the `HidraProjectFile` itself: the loader closes its handle
        # before returning, and nothing ever read the object back. See
        # `hidra_project_file`, which answers from this name.
        self._project_file_name = None

        # Strain direction ('11', '22', '33'), when this workspace represents one.
        # `None` until set: see the `direction` property for where the value comes from.
        self._direction = None

        # Masks
        self._default_mask = None
        self._mask_dict = dict()
        self._mask_source = None  # where the default mask came from (#1068)

    @property
    def name(self):
        """
        Workspace name
        :return:
        """
        return self._name

    @property
    @restores("_direction")
    def direction(self) -> str:
        """Strain direction this workspace represents -- `'11'`, `'22'` or `'33'`.

        Read-only, and **restorable**: an I/O reader rebuilding this workspace puts
        the value back through `pyrs.utilities.restorable_property.restore`, which
        writes `_direction`. It is deliberately not a read/write property -- the
        direction is decided when the workspace is created, not reassigned later.

        Two sources, in precedence order:

        1. `_direction`, set explicitly by whoever created the workspace, or
           restored by a reader.
        2. **Fallback:** the `direction` sample log. This is a compatibility shim
           for data that predates the attribute, and it is why the property can
           still answer for a workspace nobody told. It retires once every
           producer sets `_direction` explicitly.

        Note this is *not* the same as `name`, even though
        `StrainStressViewer` happens to construct its workspaces as
        `HidraWorkspace(direction)`. The two are kept separate on purpose: `name`
        is free text that only sometimes carries a direction, and aliasing them
        would make `ws.direction` answer "Combined Project Files" for
        `CombineRunsModel`'s workspace.

        Returns:
            The direction string.

        Raises:
            ValueError: If neither `_direction` nor a `direction` sample log is
                present -- a workspace with no direction has none, and saying so
                is better than returning `None` into a discriminator column.
                Also if the fallback log is not constant across sub-runs, as in a
                workspace merged from several directions: it has no single
                direction either.
        """
        if self._direction is not None:
            return self._direction
        if "direction" in self.sample_log_names:
            # Checked here rather than left to `get_sample_log_value`, whose
            # `AssertionError` for a varying log says nothing about why.
            distinct = sorted({to_text(value) for value in self.get_sample_log_values("direction")})
            if len(distinct) > 1:
                raise ValueError(
                    f"Workspace '{self._name}' has no single direction: its `direction` log varies "
                    f"across sub-runs ({distinct}), as in a workspace merged from several directions.\n"
                    "  Read the per-sub-run values with `get_sample_log_values('direction')`."
                )
        # `SampleLogs` normalises string logs to text on store, so this is already
        # `str`. Routed through the shared conversion anyway: a value can reach a
        # workspace without passing through that boundary, and the cost of assuming
        # is an `AttributeError` in whichever caller meets the other spelling.
        return to_text(self.get_sample_log_value("direction"))

    @property
    @restores("_project_file_name")
    def hidra_project_file(self) -> Optional[str]:
        """Name of the associated HiDRA project file.

        Read-only, and **restorable**: normally set as a side effect of
        `load_hidra_project`, which means a workspace rebuilt from any other
        source -- an NXstress file, say -- could not record where it came from.
        A reader restores it through
        `pyrs.utilities.restorable_property.restore`.

        Returns:
            The project file name, or None for a workspace that was not loaded
            from one and has not had the value restored.
        """
        return self._project_file_name

    @property
    def reduction_masks(self):
        """Reduction masks used for texture reduction

        Returns
        -------
        list
            list of dictionary names for reduction masks

        """
        return list(self._diff_data_set.keys())

    @property
    def calibration_file(self):
        """Name of the associated calibration file
        Returns
        -------
        """

        try:
            return self._instrument_geometry_shift._calibration_file
        except AttributeError:
            return ""

    def _load_raw_counts(self, hidra_file):
        """Load raw detector counts from HIDRA file
        :param hidra_file:
        :return:
        """
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        for sub_run_i in self._sample_logs.subruns:
            counts_vec_i = hidra_file.read_raw_counts(sub_run_i)
            self._raw_counts[sub_run_i] = counts_vec_i
        # END-FOR

        return

    def _load_reduced_diffraction_data(self, hidra_file):
        """Load reduced diffraction data from HIDRA file
        :param hidra_file: HidraProjectFile instance
        :return:
        """
        # Check inputs
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # get 2theta value
        try:
            vec_2theta = hidra_file.read_diffraction_2theta_array()
        except KeyError as key_err:
            # read_diffraction_2theta_array only raises a bare KeyError for the
            # legitimate "no REDUCED_DATA group at all" case -- an unrecognized/
            # unsupported schema instead raises RuntimeError, which is deliberately
            # NOT caught here, so it propagates instead of being silently swallowed.
            self._log.information("No reduced-diffraction data recorded in this project file ({}).".format(key_err))
            return
        # TRY-CATCH

        # Get number of spectra
        num_spec = len(hidra_file.read_sub_runs())

        # Promote to 2theta from vector to array
        if len(vec_2theta.shape) == 1:
            # convert from 1D array to 2D
            tth_size = vec_2theta.shape[0]
            matrix_2theta = np.repeat(vec_2theta.reshape(1, tth_size), num_spec, axis=0)
        else:
            matrix_2theta = vec_2theta

        # Set value
        self._2theta_matrix = np.copy(matrix_2theta)

        # initialize data set for reduced diffraction patterns
        diff_mask_list = hidra_file.read_diffraction_masks()
        for mask_name in diff_mask_list:
            if mask_name == "main":
                mask_name = None
            self._diff_data_set[mask_name] = np.ndarray(shape=(num_spec, vec_2theta.shape[0]), dtype="float")
        # END-FOR

        # Load data: all including masks / ROI
        for mask_name in diff_mask_list:
            # force to None
            if mask_name == "main":
                mask_name = None
            self._diff_data_set[mask_name] = hidra_file.read_diffraction_intensity_vector(
                mask_id=mask_name, sub_run=None
            )

        # Load data: all including masks / ROI
        for mask_name in diff_mask_list:
            # force to None
            if mask_name == "main":
                mask_name = None
            self._var_data_set[mask_name] = hidra_file.read_diffraction_variance_vector(
                mask_id=mask_name, sub_run=None
            )

            if self._var_data_set[mask_name] is None:
                self._var_data_set[mask_name] = np.sqrt(self._diff_data_set[mask_name])

        self._log.information(
            "Loaded diffraction data from {} includes : {}".format(self._project_file_name, self._diff_data_set.keys())
        )

    def _append_reduced_diffraction_data(self, hidra_file):
        """Load reduced diffraction data from HIDRA file
        :param hidra_file: HidraProjectFile instance
        :return:
        """
        # Check inputs
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # get 2theta value
        try:
            vec_2theta = hidra_file.read_diffraction_2theta_array()
        except KeyError as key_err:
            # read_diffraction_2theta_array only raises a bare KeyError for the
            # legitimate "no REDUCED_DATA group at all" case -- an unrecognized/
            # unsupported schema instead raises RuntimeError, which is deliberately
            # NOT caught here, so it propagates instead of being silently swallowed.
            self._log.information("No reduced-diffraction data recorded in this project file ({}).".format(key_err))
            return
        # TRY-CATCH

        # Get number of spectra
        num_spec = len(hidra_file.read_sub_runs())

        # Promote to 2theta from vector to array
        if len(vec_2theta.shape) == 1:
            # convert from 1D array to 2D
            tth_size = vec_2theta.shape[0]
            matrix_2theta = np.repeat(vec_2theta.reshape(1, tth_size), num_spec, axis=0)
        else:
            matrix_2theta = vec_2theta

        # Set value
        self._2theta_matrix = np.append(self._2theta_matrix, np.copy(matrix_2theta), axis=0)

        # initialize data set for reduced diffraction patterns
        diff_mask_list = hidra_file.read_diffraction_masks()

        # Load data: all including masks / ROI
        for mask_name in diff_mask_list:
            # force to None
            if mask_name == "main":
                mask_name = None
            self._diff_data_set[mask_name] = np.append(
                self._diff_data_set[mask_name],
                hidra_file.read_diffraction_intensity_vector(mask_id=mask_name, sub_run=None),
                axis=0,
            )

        # Load data: all including masks / ROI
        for mask_name in diff_mask_list:
            # force to None
            if mask_name == "main":
                mask_name = None
            self._var_data_set[mask_name] = np.append(
                self._var_data_set[mask_name],
                hidra_file.read_diffraction_variance_vector(mask_id=mask_name, sub_run=None),
                axis=0,
            )

            if self._var_data_set[mask_name] is None:
                self._var_data_set[mask_name] = np.sqrt(self._diff_data_set[mask_name])

        self._log.information(
            "Loaded diffraction data from {} includes : {}".format(self._project_file_name, self._diff_data_set.keys())
        )

    def _load_instrument(self, hidra_file):
        """Load instrument setup from HIDRA file
        :param hidra_file: HIDRA project file instance
        :return:
        """
        # Check
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # Get values
        self._instrument_setup = hidra_file.read_instrument_geometry()

    def _load_masks(self, hidra_file):
        """Load masks from Hidra project file

        Parameters
        ----------
        hidra_file :  pyrs.projectfile.file_object.HidraProjectFile
            Hidra project file instance

        Returns
        -------

        """
        # Check
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # Default mask: get value and set
        default_mask = hidra_file.read_default_masks()
        if default_mask is not None:
            self.set_detector_mask(default_mask, True)

        # User specified mask
        mask_dict = dict()
        hidra_file.read_user_masks(mask_dict)
        for mask_name in mask_dict:
            self.set_detector_mask(mask_dict[mask_name], False, mask_name)

        # where the default mask came from, as the file recorded it (#1068); a record that cannot be read
        # leaves it "not recorded" rather than stopping the file from loading
        self._mask_source = None
        try:
            mask_source = (hidra_file.read_reduction_provenance().get("reduction") or {}).get("mask")
        except Exception as read_err:  # noqa: BLE001 - the record is optional; the data must load
            self._log.warning(f"mask source could not be read: {type(read_err).__name__}: {read_err}")
            return
        if isinstance(mask_source, dict) and "source" in mask_source:
            self._mask_source = mask_source

    def _load_sample_logs(self, hidra_file):
        """Load sample logs.
        Note: this method can clear all the sample logs added previously. But it is not
            an issue in the real use cases.
        :param hidra_file:  HIDRA project file instance
        :return:
        """
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # overwrite the existing sample logs
        self._sample_logs = hidra_file.read_sample_logs()

    def _append_sample_logs(self, hidra_file):
        """Load sample logs.
        Note: this method can clear all the sample logs added previously. But it is not
            an issue in the real use cases.
        :param hidra_file:  HIDRA project file instance
        :return:
        """
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # overwrite the existing sample logs
        temp_logs = hidra_file.read_sample_logs()
        for entry in temp_logs.keys():
            self._sample_logs[entry] = np.append(self._sample_logs[entry], temp_logs[entry])

    def _load_wave_length(self, hidra_file):
        """Load wave length from HidraProject file

        Parameters
        ----------
        hidra_file : pyrs.projectfile.file_object.HidraProjectFile
            Project file (instance)

        Returns
        -------
        None

        """
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)

        # reset the wave length (dictionary) from HIDRA project file
        self._wave_length = hidra_file.read_wavelengths()

    def get_detector_2theta(self, sub_run: int) -> float:
        """Get 2theta value from sample log
        This is a special one
        :param sub_run: sub run number (integer)
        :return: float number as 2theta
        """
        sub_run = to_int("Sub run number", sub_run, min_value=0)
        try:
            two_theta = self._sample_logs[HidraConstants.TWO_THETA, sub_run]
        except KeyError as key_err:
            raise RuntimeError(
                "Unable to retrieve 2theta value ({}) from sub run {} due to missing key {}."
                "Available sample logs are {}".format(
                    HidraConstants.TWO_THETA, sub_run, key_err, self._sample_logs.keys()
                )
            )
        return two_theta[0]  # convert from np array of length 1 to a scalar

    def get_l2(self, sub_run: int) -> float:
        """Get L2 for a specific sub run
        :param sub_run: sub run number (integer)
        :return: L2 or None (i.e., using default L2)
        """
        sub_run = to_int("Sub run number", sub_run, min_value=0)

        if HidraConstants.L2 in self._sample_logs:
            # L2 is a valid sample log: get L2
            try:
                # convert from np array of length 1 to a scalar
                l2 = self._sample_logs[HidraConstants.L2, sub_run][0]
            except KeyError as key_err:
                raise RuntimeError(
                    "Unable to retrieve L2 value for {} due to {}. Available sun runs are {}".format(
                        sub_run, key_err, self._sample_logs[HidraConstants.L2]
                    )
                )
        else:
            # L2 might be unchanged
            l2 = None

        return l2

    def get_instrument_setup(self):
        """Get the handler to instrument setup
        :return:
        """

        return self._instrument_setup

    def get_detector_counts(self, sub_run: int):
        """Get the detector counts of a sub run (split)

        Parameters
        ----------
        sub_run : int
            sub run number

        Returns
        -------
        np.ndarray

        """
        sub_run = to_int("Sub run number", sub_run, min_value=0)  # consider 0 as a single sub run
        if sub_run not in self._raw_counts:
            raise RuntimeError(
                "Sub run {} does not exist in loaded raw counts. FYI loaded sub runs are {}".format(
                    sub_run, self._raw_counts.keys()
                )
            )

        return self._raw_counts[sub_run]

    def get_sub_runs(self):
        """Get sub runs that loaded to this workspace

        Returns
        -------
        np.ndarray
            1D array for sorted sub runs

        """
        if len(self._sample_logs.subruns) == 0:
            raise RuntimeError("Sub run - spectrum map has not been built")

        return self._sample_logs.subruns

    def get_wavelength(self, calibrated, throw_if_not_set, sub_run=None):
        """Get wave length

        Parameters
        ----------
        calibrated : bool
            whether the wave length is calibrated or raw
        throw_if_not_set : bool
            throw an exception if wave length is not set on the workspace
        sub_run : None or int
            sub run number for the wave length

        Returns
        -------
        float or dict

        """
        # Return the universal wave length if it is set
        if sub_run is None and self._wave_length is not None:
            return self._wave_length

        if calibrated:
            # calibrated wave length
            if self._wave_length_calibrated_dict is None:
                if throw_if_not_set:
                    raise RuntimeError("There is no calibrated wave length in HidraWorkspace {}".format(self._name))
                else:
                    wave_length_dict = None
            else:
                wave_length_dict = self._wave_length_calibrated_dict
        else:
            # native wave length
            if self._wave_length_dict is None:
                if throw_if_not_set:
                    raise RuntimeError(
                        "There is no original/native wave length in HidraWorkspace {}".format(self._name)
                    )
                else:
                    wave_length_dict = None
            else:
                wave_length_dict = self._wave_length_dict

        # Return the wave length of the sub run
        if sub_run is not None:
            return wave_length_dict[sub_run]

        return wave_length_dict

    def load_hidra_project(self, hidra_file, load_raw_counts, load_reduced_diffraction):
        """
        Load HIDRA project file
        :param hidra_file: HIDRA project file instance (not file name)
        :param load_raw_counts: Flag to load raw counts
        :param load_reduced_diffraction: Flag to load reduced diffraction data
        :return:
        """
        # Check input
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)
        # a load that fails part-way must leave no record, never the previous file's (#1163 review)
        self.clear_applied_calibration()
        self._project_file_name = hidra_file.name

        # create the spectrum map - must exist before loading the counts array.
        # NOT sorted: a file's axis is already in increasing order, and one that
        # is not is a corrupt file rather than something to quietly repair --
        # every array read after this is positionally paired with it.
        self._set_subruns(hidra_file.read_sub_runs(), sort=False)

        # load raw detector counts
        if load_raw_counts:
            self._load_raw_counts(hidra_file)

        # PRODUCTION BEHAVIOUR CHANGE: every caller loading with
        # load_raw_counts=False now gets instrument geometry it did not get before.
        # Load instrument geometry independently of load_raw_counts -- these were
        # previously (and apparently unintentionally) coupled: any project file
        # loaded with load_raw_counts=False (e.g.
        # CombineRunsModel.combine_project_files, PeakFittingModel's .h5 load
        # path) silently ended up with no instrument geometry at all, which
        # crashes NXstress.write() later (it has no None-geometry fallback).
        # Not every project file necessarily has geometry recorded (older/legacy
        # files may not), so tolerate its absence with a warning rather than
        # raising -- callers that need geometry (e.g. NXstress export) must
        # check `get_instrument_setup() is not None` themselves.
        try:
            self._load_instrument(hidra_file)
        except KeyError:
            # PRODUCTION BEHAVIOUR CHANGE: a workspace can be loaded more than once
            # (`HB2BReductionManager` reloads its session workspace), and keeping the
            # previous project's geometry here would attribute it to this project --
            # NXstress would then write it. Absent geometry is recorded as absent.
            self._instrument_setup = None
            _logger.warning(
                "No instrument geometry found in HiDRA project file '%s' -- features that require it "
                "(e.g. NXstress export) will not be available for this workspace.",
                hidra_file.name,
            )

        # load reduced diffraction
        if load_reduced_diffraction:
            self._load_reduced_diffraction_data(hidra_file)

        # load sample logs
        self._load_sample_logs(hidra_file)

        # load masks
        self._load_masks(hidra_file)

        # load the wave length
        self._load_wave_length(hidra_file)

        # last: a record rebuilt from an older file needs the sample logs and geometry loaded above
        self._applied_calibration = self._read_applied_calibration(hidra_file)
        self._calibration_mismatches = []

    def append_hidra_project(self, hidra_file):
        """
        Load HIDRA project file
        :param hidra_file: HIDRA project file instance (not file name)
        :param load_raw_counts: Flag to load raw counts
        :param load_reduced_diffraction: Flag to load reduced diffraction data
        :return:
        """
        # Check input
        checkdatatypes.check_type("HIDRA project file", hidra_file, HidraProjectFile)
        self._project_file_name = hidra_file.name
        # set aside while the file is appended, and restored only once its calibration matches: a combine that
        # fails part-way leaves data with no record, never the first file's (#1163 review)
        before = self._applied_calibration
        self._applied_calibration = None

        # create the spectrum map - must exist before loading the counts array
        append_list = np.arange(len(hidra_file.read_sub_runs())) + 1 + self._sample_logs.subruns.size
        self._sample_logs.append_subruns(append_list)

        # # load reduced diffraction
        self._append_reduced_diffraction_data(hidra_file)

        # load sample logs
        self._append_sample_logs(hidra_file)

        # the combined data carry one calibration only if every file carries the same (#1141); #1140 refuses.
        # Read only while the data before it still carry one: it is a second load of the file.
        if before is not None:
            appended = self._appended_calibration(hidra_file)
            if appended is None or not appended.same_calibration_as(before):
                carries = "no known calibration, unlike" if appended is None else "another calibration than"
                reason = f"{hidra_file.name} carries {carries} the data before it"
                self._log.warning(f"{reason}; the combined data record no applied calibration")
                self._calibration_mismatches.append(reason)
            else:
                self._applied_calibration = before

        # # load masks
        # self._load_masks(hidra_file)

    def get_detector_mask(self, is_default, mask_id=None):
        """Get detector mask

        Parameters
        ----------
        is_default : bool
            If True, get the default detector mask
        mask_id : str
            with is_default is False, get the user-specified mask/ROI

        Returns
        -------
        np.ndarray or None
            detector mask.  None in case no default detector mask

        """
        # Default mask
        if is_default:
            return self._default_mask

        # User-specific mask
        if mask_id not in self._mask_dict:
            raise RuntimeError(
                "Mask ID {} does not exist in HidraWorkspace {}.  Available masks are {}".format(
                    mask_id, self._name, self._mask_dict.keys()
                )
            )

        return self._mask_dict[mask_id]

    def get_detector_shift(self):
        """
        Get detector geometry shift
        :return: AnglerDetectorShift instance
        """
        return self._instrument_geometry_shift

    def get_reduced_diffraction_data_set(self, mask_id=None):
        """Get reduced diffraction data set including 2theta and intensities

        Get the full data set (matrix) of reduced diffraction pattern in 2theta unit

        Parameters
        ----------
        mask_id : str or None
            None (as default main) or ID as a String

        Returns
        -------
        ndarray, ndarray
            2theta in 2D array
            intensities in 2D array

        """
        # Check
        if mask_id is None:
            # mask_id is 'main'
            pass
        else:
            checkdatatypes.check_string_variable("Mask ID", mask_id)

        # Vector 2theta
        matrix_2theta = self._2theta_matrix.copy()

        try:
            intensity_matrix = self._diff_data_set[mask_id].copy()
        except KeyError:
            raise RuntimeError(
                "Mask ID {} does not exist in reduced diffraction pattern. The available masks are {}".format(
                    mask_id, self._diff_data_set.keys()
                )
            )

        try:
            variance_matrix = self._var_data_set[mask_id].copy()
        except KeyError:
            raise RuntimeError(
                "Mask ID {} does not exist in reduced diffraction pattern. The available masks are {}".format(
                    mask_id, self._var_data_set.keys()
                )
            )

        return matrix_2theta, intensity_matrix, variance_matrix

    def get_reduced_diffraction_data_2theta(self, sub_run: int) -> np.ndarray:
        """Get 2theta vector of reduced diffraction data

        Parameters
        ----------
        sub_run : int
            sub run number

        Returns
        -------
        np.ndarray
            vector of 2theta

        """
        # Check inputs
        sub_run = to_int("Sub run number", sub_run, min_value=1)
        # Get spectrum index
        spec_index = self._sample_logs.get_subrun_indices(sub_run)[0]
        # Vector 2theta
        vec_2theta = self._2theta_matrix[spec_index][:]

        return vec_2theta

    def get_reduced_diffraction_data(
        self, sub_run: int, mask_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get data set of a single diffraction pattern

        Parameters
        ----------
        sub_run: int
            sub run number (integer)
        mask_id : str or None
            None (as default main) or ID as a String
        Returns
        -------
        np.ndarray, np.ndarray, np.ndarray
            vector 2theta, vector intensity, vector variance

        """
        # Check inputs
        # sub run number might start from 0
        sub_run = to_int("Sub run number", sub_run, min_value=0)
        if mask_id is None:
            # mask_id = 'main'
            pass
        else:
            checkdatatypes.check_string_variable("Mask ID", mask_id)

        spec_index = self._sample_logs.get_subrun_indices(sub_run)[0]

        # Vector 2theta
        vec_2theta = self._2theta_matrix[spec_index][:]

        # Vector intensity
        try:
            vec_intensity = self._diff_data_set[mask_id][spec_index].copy()
        except KeyError:
            raise RuntimeError(
                "Mask ID {} does not exist in reduced diffraction pattern. The available masks are {}".format(
                    mask_id, self._diff_data_set.keys()
                )
            )
        try:
            vec_variance = self._var_data_set[mask_id][spec_index].copy()
        except KeyError:
            raise RuntimeError(
                "Mask ID {} does not exist in reduced diffraction pattern. The available masks are {}".format(
                    mask_id, self._var_data_set.keys()
                )
            )

        return vec_2theta, vec_intensity, vec_variance

    def get_mask_ids(self):
        """
        Returns
        -------
        array list of mask ids

        """
        return list(self._diff_data_set.keys())

    def get_sample_log_names(self):
        return sorted(self._sample_logs.keys())

    def get_sample_log_value(self, sample_log_name, sub_run=None):
        """

        Parameters
        ----------
        sample_log_name
        sub_run

        Returns
        -------
        float
            time-averaged sample log value for this sub run

        """
        checkdatatypes.check_string_variable("Sample log name", sample_log_name, list(self._sample_logs.keys()))

        log_value = self._sample_logs[sample_log_name, sub_run]

        if isinstance(log_value, np.ndarray):
            if log_value.shape == (1,):  # only one log value
                log_value = log_value[0]
            else:
                log_set = set(log_value)
                if len(log_set) == 1:  # all the values are the same
                    log_value = log_set.pop()
                else:
                    msg = "Single log {} (= {}) is a np array with multiple items(shape = {})".format(
                        sample_log_name, log_value, log_value.shape
                    )
                    raise AssertionError(msg)

        return log_value

    def get_sample_log_values(self, sample_log_name, sub_runs=None):
        """Get ONE INDIVIDUAL sample log's values as a vector

        Exceptions
        ----------
        RuntimeError : if sample log name not in sample_log_dict

        Parameters
        ----------
        sample_log_name : str
            sample_log_name
        sub_runs : list or ndarray or None
            None for all log values, List/ndarray for selected sub runs
        Returns
        -------
        ndarray
            sample log values ordered by sub run numbers with given sub runs or all sub runs

        """
        if sample_log_name == HidraConstants.SUB_RUNS and sample_log_name not in self._sample_logs.keys():
            return self.get_sub_runs()

        checkdatatypes.check_string_variable("Sample log name", sample_log_name, list(self._sample_logs.keys()))

        return self._sample_logs[sample_log_name, sub_runs]

    def get_sample_log_units(self, sample_log_name):
        return self._sample_logs.units(sample_log_name)

    def get_pointlist(self, subruns=None):
        """Get list PointList from the SampleLogs"""
        return self._sample_logs.get_pointlist(subruns)

    def get_spectrum_index(self, sub_run: int) -> Any:
        """
        Get spectrum (index) from sub run number
        :param sub_run: sub run number (integer)
        :return:
        """
        sub_run = to_int("Sub run number", sub_run, min_value=0)

        return self._sample_logs.get_subrun_indices(sub_run)[0]

    def get_sub_runs_from_spectrum(self, spectra):
        """Get sub runs corresponding to spectra (same as ws index)
        :param spectra: list/vector/array of spectra (workspace indexes)
        :return:
        """
        if not (isinstance(spectra, list) or isinstance(spectra, np.ndarray)):
            raise AssertionError("{} must be list or array".format(type(spectra)))

        return self._sample_logs.subruns[spectra]

    def has_raw_data(self, sub_run: int) -> bool:
        """Check whether a raw file that has been loaded
        :param sub_run: sub run number (integer)
        :return:
        """
        sub_run = to_int("Sub run", sub_run, min_value=1)

        return sub_run in self._raw_counts

    def has_sample_log(self, sample_log_name):
        """
        check whether a certain sample log exists in the workspace (very likely loaded from file)
        :param sample_log_name: sample log name
        :return:
        """
        # Check inputs
        checkdatatypes.check_string_variable("Sample log name", sample_log_name)

        has_log = sample_log_name in self._sample_logs

        return has_log

    def set_detector_shift(self, detector_shift):
        """
        set detector geometry shift
        :detector_shift: DENEXDetectorShift instance
        """
        self._instrument_geometry_shift = detector_shift

    def _read_applied_calibration(self, hidra_file) -> Optional[AppliedCalibration]:
        """The calibration a project file's reduced data carry (#1141).

        A file written since #1141 stores it. A file reduced with a calibration file between #1053 and #1141 has it
        rebuilt from what the file states (:meth:`AppliedCalibration.from_reduction_record`). None when the file
        records no calibration (reduced before #1053), its record says "unknown" or "none", or it is corrupt or
        cannot be rebuilt; each is reported. The file still loads: data without a known calibration are refused only
        where one is needed.
        """
        if hidra_file.has_applied_calibration():
            try:
                return hidra_file.read_applied_calibration()
            except ValueError as corrupt:
                self._log.warning(str(corrupt))
                return None
        # written before #1141: rebuilt from its calibration record, if any
        try:
            record = hidra_file.read_reduction_provenance()
        except ValueError as unreadable:  # e.g. a record whose JSON is damaged
            self._log.warning(f"{hidra_file.name}: the calibration record cannot be read: {unreadable}")
            return None
        if "source" not in record:
            self._log.information(
                f"{hidra_file.name}: no calibration record (reduced by PyRS before 3.0, or never reduced)"
            )
            return None
        try:
            return AppliedCalibration.from_reduction_record(record, workspace=self, where=hidra_file.name)
        # what from_reduction_record raises for a record it refuses, and what a damaged file's logs or geometry raise
        # on the way: the file still loads, without a calibration (#1163 review)
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError) as unusable:
            self._log.warning(f"{hidra_file.name}: the applied calibration cannot be rebuilt: {unusable!r}")
            return None

    def _appended_calibration(self, hidra_file: HidraProjectFile) -> Optional[AppliedCalibration]:
        """The calibration an appended project file's data carry, read from that file alone.

        An older file's record is rebuilt from its own sub-runs' logs and its own geometry: the combined workspace
        holds the first file's geometry, which would give the appended file the first file's distance.

        Returns:
            The record, or None when the file carries no known calibration.
        """
        alone = HidraWorkspace(f"{self._name} (appended {hidra_file.name})")
        alone.load_hidra_project(hidra_file, load_raw_counts=False, load_reduced_diffraction=False)
        return alone._applied_calibration

    def set_applied_calibration(self, calibration: AppliedCalibration) -> None:
        """Record the calibration applied to this workspace's reduced data (#1141).

        Args:
            calibration: What the reduction applied.

        Raises:
            TypeError: If `calibration` is not an AppliedCalibration.
        """
        if not isinstance(calibration, AppliedCalibration):
            raise TypeError(f"calibration must be an AppliedCalibration, got {type(calibration).__name__}")
        self._applied_calibration = calibration

    def clear_applied_calibration(self) -> None:
        """Forget the applied calibration.

        A reduction calls it before it changes the reduced data, so data a failed reduction leaves behind carry no
        calibration rather than the earlier one (#1141).
        """
        self._applied_calibration = None
        self._calibration_mismatches = []

    @property
    def calibration_mismatches(self) -> List[str]:
        """The appended files that left combined data without a calibration, and why (a copy; empty if none)."""
        return list(self._calibration_mismatches)

    def has_applied_calibration(self) -> bool:
        """Whether the calibration applied to this workspace's reduced data is known (#1141)."""
        return self._applied_calibration is not None

    def get_applied_calibration(self) -> AppliedCalibration:
        """The calibration applied to this workspace's reduced data (#1141).

        Unlike :meth:`get_detector_shift`, the request for the next reduction, this is what was applied.

        Raises:
            RuntimeError: If it is not known: the data were neither reduced in this session nor loaded with a
                calibration record.
        """
        if self._applied_calibration is None:
            origin = f" (from {self._project_file_name})" if self._project_file_name else ""
            if self._calibration_mismatches:
                raise RuntimeError(
                    f"workspace {self._name!r}{origin} has no applied calibration: it combines files whose "
                    f"calibrations differ ({'; '.join(self._calibration_mismatches)}); data with different "
                    "calibrations cannot be saved or analysed as one"
                )
            raise RuntimeError(
                f"workspace {self._name!r}{origin} has no applied calibration: it was neither reduced in this session "
                "nor loaded with a calibration record (reduced by PyRS before 3.0, or without a calibration file by a "
                '3.0 development version, or an "unknown" or corrupt record); reduce the data again'
            )
        return self._applied_calibration

    def set_instrument_geometry(self, instrument):
        self._instrument_setup = instrument

    def set_detector_mask(self, mask_array, is_default, mask_id=None):
        """Set mask array to HidraWorkspace

        Record the mask to HidraWorkspace future reference

        Parameters
        ----------
        mask_array : np.darray
            mask bit for each pixel
        is_default : bool
            whether this mask is the default mask from beginning
        mask_id : str
            ID for mask

        Returns
        -------

        """
        checkdatatypes.check_numpy_arrays("Detector mask", [mask_array], None, False)

        # Convert mask to 1D array
        if len(mask_array.shape) == 2:
            # rule out unexpected shape
            if mask_array.shape[1] != 1:
                raise RuntimeError("Mask array with shape {} is not acceptable".format(mask_array.shape))
            # convert from (N, 1) to (N,)
            num_pixels = mask_array.shape[0]
            mask_array = mask_array.reshape((num_pixels,))
        # END-IF

        if is_default:
            self._default_mask = mask_array
        else:
            checkdatatypes.check_string_variable("Mask ID", mask_id, allow_empty=False)
            self._mask_dict[mask_id] = mask_array

    def set_detector_mask_source(self, source):
        """Record where the default mask came from (#1068)

        Parameters
        ----------
        source : dict
            ``{"source": "file", "file": ..., "sha256": ...}`` for a mask file, ``{"source": "none"}`` for
            no mask
        """
        if not isinstance(source, dict) or "source" not in source:
            raise ValueError(f"mask source must be a dict with a 'source' key, got {source!r}")
        self._mask_source = dict(source)

    def get_detector_mask_source(self):
        """Where the default mask came from (#1068); ``{"source": "not recorded"}`` if unknown, e.g. for a
        project file reduced before this was recorded."""
        return dict(self._mask_source) if self._mask_source is not None else {"source": "not recorded"}

    def set_raw_counts(self, sub_run_number, counts):
        """
        Set the raw counts to
        :param sub_run_number: integer for sub run number
        :param counts: ndarray of detector counts
        :return:
        """
        checkdatatypes.check_numpy_arrays("Counts", [counts], dimension=None, check_same_shape=False)

        if len(counts.shape) == 2 and counts.shape[1] == 1:
            # 1D array in 2D format: set to 1D array
            counts = counts.reshape((counts.shape[0],))

        self._raw_counts[int(sub_run_number)] = counts

    def set_reduced_diffraction_data(
        self,
        sub_run: int,
        mask_id: Optional[str],
        two_theta_array: np.ndarray,
        intensity_array: np.ndarray,
        variances_array: Optional[np.ndarray] = None,
    ) -> None:
        """Set reduced diffraction data to workspace

        Parameters
        ----------
        sub_run : int
            sub run number
        mask_id : None or str
            mask ID.  None for no-mask or masked by default/universal detector masks on edges
        two_theta_array : np.ndarray
            2theta bins (center)
        intensity_array : np.ndarray
            histogrammed intensities
        variances_array : np.ndarray
            histogrammed variances

        Returns
        -------
        None

        """
        # Check status of reducer whether sub run number and spectrum are initialized
        if len(self._sample_logs.subruns) == 0:
            raise RuntimeError("Sub run - spectrum map has not been set up yet!")

        # Check inputs
        # sub run number valid or not
        sub_run = to_int("Sub run number", sub_run, min_value=1)
        if mask_id is not None:
            checkdatatypes.check_string_variable("Mask ID", mask_id)
        # two theta array and intensity array shall match on size
        if two_theta_array.shape != intensity_array.shape:
            raise RuntimeError(
                "Two theta array (bin centers) must have same dimension as intensity array. "
                "Now they are {} and {}".format(two_theta_array.shape, intensity_array.shape)
            )

        # Set 2-theta 2D array
        if self._2theta_matrix is None or len(self._2theta_matrix.shape) != 2:
            # First time set up or legacy from input file: create the 2D array
            num_sub_runs = len(self._sample_logs.subruns)
            # 2theta and intensities are always float64: taking the input's dtype truncated 2theta to
            # whole degrees for integer counts
            self._2theta_matrix = np.ndarray(shape=(num_sub_runs, two_theta_array.shape[0]), dtype=np.float64)

            # set the diffraction data (2D) array with new dimension
            num_sub_runs = len(self._sample_logs.subruns)
            self._diff_data_set[mask_id] = np.ndarray(shape=(num_sub_runs, intensity_array.shape[0]), dtype=np.float64)

            if variances_array is None:
                temp_intensity_array = intensity_array.copy()
                temp_intensity_array[temp_intensity_array < 1] = 1
                variances_array = np.sqrt(temp_intensity_array)
                del temp_intensity_array

            # END-IF

            # set the diffraction data (2D) array with new dimension
            num_sub_runs = len(self._sample_logs.subruns)
            self._var_data_set[mask_id] = np.ndarray(
                shape=(num_sub_runs, variances_array.shape[0]), dtype=variances_array.dtype
            )

        elif mask_id not in self._diff_data_set:
            # A new mask: reset the diff_data_set again
            num_sub_runs = len(self._sample_logs.subruns)
            self._diff_data_set[mask_id] = np.ndarray(shape=(num_sub_runs, intensity_array.shape[0]), dtype=np.float64)

            # set the diffraction data (2D) array with new dimension
            num_sub_runs = len(self._sample_logs.subruns)
            if variances_array is None:
                raise RuntimeError("Did not expect None for variances")
            else:
                self._var_data_set[mask_id] = np.ndarray(
                    shape=(num_sub_runs, variances_array.shape[0]), dtype=variances_array.dtype
                )

        # END-IF

        # Get spectrum index from sub run number
        spec_id = self._sample_logs.get_subrun_indices(sub_run)[0]

        # Another sanity check on the size of 2theta and intensity
        if (
            self._2theta_matrix.shape[1] != two_theta_array.shape[0]
            or self._diff_data_set[mask_id].shape[1] != intensity_array.shape[0]
        ):
            # Need to check if previously set
            raise RuntimeError(
                "2theta vector are different between parent method set {} and "
                "reduction engine returned {} OR "
                "Histogram (shape: {}) to set does not match data diffraction data set defined in "
                "worksapce (shape: {})".format(
                    self._2theta_matrix.shape,
                    two_theta_array.shape,
                    intensity_array.shape[0],
                    self._diff_data_set[mask_id].shape[1],
                )
            )
        # END-IF-ELSE

        # Set 2theta array
        self._2theta_matrix[spec_id] = two_theta_array
        # Set intensity
        self._diff_data_set[mask_id][spec_id] = intensity_array
        # Set variances
        self._var_data_set[mask_id][spec_id] = variances_array

    def set_sample_log(self, log_name, sub_runs, log_value_array, units=""):
        """Set sample log value for each sub run, i.e., average value in each sub run

        Parameters
        ----------
        log_name : str
            sample log name
        sub_runs: ndarray
            sub runs with same shape as log_value_array
        log_value_array : ndarray
            log values
        units: str
            Units of the sample log

        Returns
        -------
        None
        """
        # Check inputs
        checkdatatypes.check_string_variable("Log name", log_name)
        checkdatatypes.check_numpy_arrays("Sub runs and log values", [sub_runs, log_value_array], 1, True)
        if len(self._sample_logs) > 0:
            # Its result was once discarded, so a log with the right length and the
            # wrong sub-runs was stored against sub-runs it was not measured at.
            if not self._sample_logs.matching_subruns(sub_runs):
                raise RuntimeError(
                    f"Sample log '{log_name}' is given for sub-runs {np.atleast_1d(sub_runs).tolist()}, "
                    f"but this workspace's sub-runs are {self._sample_logs.subruns.raw_copy().tolist()}."
                )
        else:
            # NOT sorted: `log_value_array` is paired with `sub_runs` positionally,
            # so reordering the axis alone would reattribute every value. See
            # `_set_subruns`.
            self._set_subruns(sub_runs, sort=False)

        # Set sub runs and log value, units to dictionary
        self._sample_logs[log_name, units] = np.atleast_1d(log_value_array)

    def _set_subruns(self, sub_runs, *, sort: bool) -> None:
        """The one place this workspace's sub-run axis is assigned.

        Two callers need it and they need different things, which is why `sort`
        is a required keyword rather than a default: writing it out at each call
        site is the point.

        `set_sub_runs` sets the axis alone and sorts, because there is nothing
        for a reordering to misalign. `set_sample_log` must **not**, because the
        values it stores are paired with `sub_runs` *positionally* -- sorting the
        axis while leaving the values alone silently reattributes every one of
        them:

            axis as given    : sub-runs [3, 1, 2] <-> vx [30.0, 10.0, 20.0]
            axis sorted only : sub-run 1 -> 30.0, which was measured at sub-run 3

        and nothing raises, because the lengths still agree. Unsorted input there
        is refused by `SubRuns.set` instead, which is the layer that owns the
        increasing-order invariant and states it in its own words.

        Args:
            sub_runs: The sub-run numbers.
            sort: Whether to order them first. False leaves the caller's order,
                and a non-increasing one is then rejected downstream.

        Raises:
            RuntimeError: From `SubRuns.set`, if the axis is already set to
                different values, or if `sort` is False and the input is not in
                increasing order.
        """
        self._require_rows_match(sub_runs, source="the sub-run axis being set")
        self._sample_logs.subruns = sorted(sub_runs) if sort else np.atleast_1d(sub_runs)

    def _require_rows_match(self, sub_runs, *, source: str) -> None:
        """Refuse a sub-run axis that this workspace's data disagree with.

        Every per-sub-run array is paired with the axis positionally, so a row
        count that differs is not a difference of opinion: one of them is wrong,
        and nothing downstream can tell which. `set_reduced_diffraction_data_set`
        checks the other direction -- data arriving after the axis.

        Args:
            sub_runs: The axis about to be used.
            source: What supplies that axis, for the message.

        Raises:
            RuntimeError: If the reduced data's first axis disagrees with the
                axis's length, or raw counts are held for a sub-run not on it.
        """
        sub_runs = np.atleast_1d(np.asarray(sub_runs))
        rows = {}
        if self._2theta_matrix is not None:
            rows["two-theta matrix"] = np.asarray(self._2theta_matrix).shape[0]
        for label, data_set in (("intensities", self._diff_data_set), ("variances", self._var_data_set)):
            for mask_id, values in data_set.items():
                rows[f"{label}[{mask_id!r}]"] = np.asarray(values).shape[0]
        problems = [f"{n} row(s) of {label}" for label, n in rows.items() if n != len(sub_runs)]
        # Raw counts are set one sub-run at a time, so fewer than the axis is normal.
        stray = sorted(set(self._raw_counts) - {int(n) for n in sub_runs})
        if stray:
            problems.append(f"raw counts for sub-run(s) {stray}")
        if problems:
            raise RuntimeError(
                f"{source} has sub-runs {sub_runs.tolist()}, but this workspace holds "
                + ", ".join(problems)
                + "; each is paired with the sub-run axis."
            )

    def set_sub_runs(self, sub_runs):
        """Set sub runs to this workspace

        Including create the sub run and spectrum map

        Parameters
        ----------
        sub_runs: list
            list of integers as sub runs
        Returns
        -------

        """
        # Sorted: this method sets the axis alone, with no values to be
        # reattributed by reordering it. See `_set_subruns`.
        self._set_subruns(sub_runs, sort=True)

    def save_experimental_data(self, hidra_project, sub_runs=None, ignore_raw_counts=False):
        """Save experimental data including raw counts and sample logs to HiDRA project file

        Export (aka save) raw detector counts and sample logs from this HidraWorkspace to a HiDRA project file

        Exporting sub run's counts is an option

        Parameters
        ----------
        hidra_project: HidraProjectFile
            reference to a HyDra project file
        sub_runs: None or list/ndarray(1D)
            None for exporting all or the specified sub runs
        ignore_raw_counts : bool
            flag to not to export raw counts to file

        Returns
        -------
        None
        """
        # Add raw counts if it is specified to save
        if not ignore_raw_counts:
            for sub_run_i in self._raw_counts.keys():
                if sub_runs is None or sub_run_i in sub_runs:
                    hidra_project.append_raw_counts(sub_run_i, self._raw_counts[sub_run_i])
                else:
                    self._log.warning("sub run {} is not exported to {}".format(sub_run_i, hidra_project.name))
                # END-IF-ELSE
            # END-FOR

        # Add entry for sub runs (first)
        if sub_runs is None:
            # all sub runs
            sub_runs_array = np.array(self._sample_logs.subruns)
        elif isinstance(sub_runs, list):
            # convert to ndarray
            sub_runs_array = np.array(sub_runs)
        else:
            # same thing
            sub_runs_array = sub_runs
        hidra_project.append_experiment_log(HidraConstants.SUB_RUNS, sub_runs_array)

        # Add regular sample logs
        for log_name in self._sample_logs.keys():
            # no operation on 'sub run': skip
            if log_name == HidraConstants.SUB_RUNS:
                continue

            # Convert each sample log to a np array
            sample_log_value = self.get_sample_log_values(sample_log_name=log_name, sub_runs=sub_runs)
            sample_log_units = self.get_sample_log_units(log_name)

            # A blank log is written as "" -- never as a placeholder such as "None",
            # which would make a log set to the empty string (left unfilled by the
            # user, or by ADARA) indistinguishable from one that was never set.

            # Add log value to project file
            hidra_project.append_experiment_log(log_name, sample_log_value, units=sample_log_units)
        # END-FOR

        # Save default mask
        if self._default_mask is not None:
            hidra_project.write_mask_detector_array(HidraConstants.DEFAULT_MASK, self._default_mask)

        # Save other masks
        for mask_id in self._mask_dict:
            hidra_project.write_mask_detector_array(mask_id, self._mask_dict[mask_id])

        # Save wave length
        self.save_wavelength(hidra_project)

    def save_wavelength(self, hidra_project):
        if self._wave_length is not None:
            hidra_project.write_wavelength(self._wave_length)

    def save_reduced_diffraction_data(self, hidra_project, sub_runs=None):
        """Save reduced diffraction data to HiDRA project file
        Parameters
        ----------
        hidra_project: HidraProjectFile
            reference to a HyDra project file
        sub_runs: None or list/ndarray(1D)
            None for exporting all or the specified sub runs

        Returns
        -------
        None
        """

        checkdatatypes.check_type("HIDRA project file", hidra_project, HidraProjectFile)

        # Add entry for sub runs (first)
        if sub_runs is None:
            # all sub runs
            sub_runs_array = np.array(self._sample_logs.subruns)
        elif isinstance(sub_runs, list):
            # convert to ndarray
            sub_runs_array = np.array(sub_runs)
        else:
            # same thing
            sub_runs_array = sub_runs

        if len(self._raw_counts.keys()) == len(sub_runs_array):
            hidra_project.write_reduced_diffraction_data_set(
                self._2theta_matrix, self._diff_data_set, self._var_data_set
            )
        else:
            if type(sub_runs) is list:
                sub_runs = np.array(sub_runs)

            _diff_data_temp = {}
            _var_data_temp = {}

            for diff_key in list(self._diff_data_set.keys()):
                if diff_key is not None:
                    if "_var" in diff_key:
                        continue

                # sub_runs - 1 is used to convert sub_run naming into a np index
                _diff_data_temp[diff_key] = self._diff_data_set[diff_key][sub_runs_array - 1]
                _var_data_temp[diff_key] = self._var_data_set[diff_key][sub_runs_array - 1]

            hidra_project.write_reduced_diffraction_data_set(
                self._2theta_matrix[sub_runs_array - 1], _diff_data_temp, _var_data_temp
            )

    @property
    def sample_log_names(self):
        """
        return the sample log names
        :return:
        """
        return sorted(self._sample_logs.keys())

    @property
    def sample_logs_for_plot(self):
        """Get names of sample logs that can be plotted, i.e., the log values are integer or float"""
        return sorted(self._sample_logs.plottable_logs)

    def set_wavelength(self, wave_length, calibrated):
        """Set wave length which could be either a float (uniform) or a dictionary
        :param wave_length:
        :param calibrated: Flag for calibrated wave length
        :return:
        """
        # Set universal wave length
        self._wave_length = wave_length

        # Get the sub runs
        sub_runs = self.get_sub_runs()

        if isinstance(wave_length, float):
            # single wave length value
            wl_dict = dict()
            for sub_run in sub_runs:
                wl_dict[sub_run] = wave_length
        elif isinstance(wave_length, dict):
            # already in the dictionary format: check the sub runs
            dict_keys = sorted(wave_length.keys())
            if dict_keys != sub_runs:
                raise RuntimeError("Input wave length dictionary has different set of sub runs")
            wl_dict = wave_length
        else:
            # unsupported format
            raise RuntimeError("Wave length {} in format {} is not supported.".format(wave_length, type(wave_length)))

        # Set to desired target
        if calibrated:
            self._wave_length_calibrated_dict = wl_dict
        else:
            self._wave_length_dict = wl_dict

    def set_sample_logs_from_object(self, sample_logs):
        """Replace the current sample logs with the provided SampleLogs object.

        Parameters
        ----------
        sample_logs : SampleLogs
            Complete SampleLogs object to set

        Returns
        -------
        None
        """
        self._require_rows_match(sample_logs.subruns.raw_copy(), source="the replacement sample logs")
        self._sample_logs = sample_logs

    def set_nominal_wavelength(self, wavelength: float) -> None:
        """Set the uncalibrated wavelength of every sub-run, and forget any calibrated one.

        A reduction without a calibration file calls it, so that data reduced again without one are not saved with
        an earlier calibration file's wavelength (#1163 review).

        Args:
            wavelength: The nominal wavelength (A) of the run's monochromator setting.
        """
        self.set_wavelength(float(wavelength), False)
        self._wave_length_calibrated_dict = None

    def set_wavelength_from_value(self, wavelength):
        """Set the universal wavelength (not per-subrun).

        Parameters
        ----------
        wavelength : float
            Wavelength value to set

        Returns
        -------
        None
        """
        self._wave_length = wavelength

    def set_reduced_diffraction_data_set(self, two_theta_matrix, diff_data_set, var_data_set):
        """Set the full reduced diffraction data matrices directly.

        Parameters
        ----------
        two_theta_matrix : np.ndarray
            2D array, shape (n_subruns, n_2theta)
        diff_data_set : dict
            {mask_id: np.ndarray} intensity matrices
        var_data_set : dict
            {mask_id: np.ndarray} variance matrices

        Returns
        -------
        None
        """
        two_theta_matrix = np.asarray(two_theta_matrix)
        if two_theta_matrix.ndim != 2:
            raise RuntimeError(
                f"`two_theta_matrix` must be 2-D, (n_subruns, n_2theta); got shape {two_theta_matrix.shape}."
            )

        # Every array here is sampled on the same axes, so a disagreement is not a
        # difference of opinion -- it is one of them being wrong. Unchecked, the
        # mismatch is silent: NXstress takes its two-theta rows from this matrix and
        # sizes other rows from the sub-run count, so a workspace whose arrays
        # disagree writes a diffractogram whose rows do not correspond to its scan
        # points. With several workspaces in one NXentry it is worse than local --
        # one bad input shifts every later input onto the wrong rows.
        for label, data_set in (("diff_data_set", diff_data_set), ("var_data_set", var_data_set)):
            for mask_id, values in data_set.items():
                shape = np.asarray(values).shape
                if shape != two_theta_matrix.shape:
                    raise RuntimeError(
                        f"`{label}[{mask_id!r}]` has shape {shape}, but `two_theta_matrix` has "
                        f"{two_theta_matrix.shape}; they are sampled on the same axes and must agree."
                    )

        # Checked only when the sub-runs are already known: some callers populate
        # diffraction data first. When they are known, they are authoritative --
        # `scan_point` is written from them, not from these arrays.
        sub_runs = self._sample_logs.subruns
        if len(sub_runs) and two_theta_matrix.shape[0] != len(sub_runs):
            raise RuntimeError(
                f"`two_theta_matrix` has {two_theta_matrix.shape[0]} row(s) but this workspace has "
                f"{len(sub_runs)} sub-run(s); the first axis of the reduced data is the scan-point axis."
            )

        self._2theta_matrix = np.copy(two_theta_matrix)
        self._diff_data_set = {k: np.copy(v) for k, v in diff_data_set.items()}
        self._var_data_set = {k: np.copy(v) for k, v in var_data_set.items()}

    def set_masks_from_dict(self, default_mask, mask_dict):
        """Set detector masks from explicit arrays.

        Parameters
        ----------
        default_mask : np.ndarray or None
            Default mask array, or None if no default
        mask_dict : dict
            {mask_name: mask_array}

        Returns
        -------
        None
        """
        if default_mask is not None:
            self.set_detector_mask(default_mask, True)
        for name, arr in mask_dict.items():
            self.set_detector_mask(arr, False, name)

    def reset_diffraction_data(self):
        """Reset the data structures to store the diffraction data set

        Returns
        -------
        None

        """
        self._2theta_matrix = None
