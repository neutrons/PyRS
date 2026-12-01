# Class providing a series of static methods to work with files
from pyrs.utilities import checkdatatypes
from pyrs.core.instrument_geometry import DENEXDetectorShift, DENEXDetectorGeometry
import json
import math


def check_calibration_dictionary(calib_dict):
    """Check calibration file input

    The 2theta offset is stored as ``TTH_0`` (as written by ``DENEXDetectorShift.convert_to_dict``);
    files using the legacy key ``two_theta_0`` are accepted and moved to ``TTH_0`` (#1021). Missing
    parameters are set to 0 with an error of -1.

    Parameters
    ----------
    calib_dict: dictionary
        dictionary with calibration

    Returns
    -------
    calib_dict: dictionary
        dictionary with calibration

    Raises
    ------
    ValueError
        If the file gives both ``TTH_0`` and ``two_theta_0`` (or their errors) with different values.

    """
    for key, legacy in (("TTH_0", "two_theta_0"), ("error_TTH_0", "error_two_theta_0")):
        if legacy in calib_dict:
            if key in calib_dict and float(calib_dict[key]) != float(calib_dict[legacy]):
                raise ValueError(
                    "Calibration gives both {} = {} and legacy {} = {}; they must agree".format(
                        key, calib_dict[key], legacy, calib_dict[legacy]
                    )
                )
            calib_dict[key] = calib_dict.pop(legacy)

    keys = ["Lambda", "Rot_x", "Rot_y", "Rot_z", "Shift_x", "Shift_y", "Shift_z", "TTH_0"]

    for key in keys:
        if key not in calib_dict:
            calib_dict[key] = 0
            calib_dict["error_{}".format(key)] = -1
    # TTH_0 used to be ignored, so a file giving it without its error loaded; keep accepting such files
    calib_dict.setdefault("error_TTH_0", -1)

    return calib_dict


def check_calibration_status(status):
    """Verify that a calibration's optimizer status indicates it was actually refined

    The ``Status`` field stored in a calibration JSON file is the exit code from the
    ``scipy.optimize.least_squares`` call used to refine the calibration
    (see ``pyrs.calibration.mantid_peakfit_calibration``). That field is initialized
    to ``-1`` before any refinement has run, and negative values in general indicate
    the optimizer never produced a valid result. Applying such a calibration to
    reduction would silently shift every reduced pattern with no diagnostic.

    Note that ``status == 0`` (scipy's "maximum number of function evaluations
    exceeded" code, meaning the optimizer ran but did not converge) is currently
    accepted rather than rejected; only negative codes are treated as invalid here.

    Parameters
    ----------
    status : int
        Value of the calibration's ``Status`` field, as returned by
        :func:`read_calibration_json_file`.

    Raises
    ------
    RuntimeError
        If ``status`` is negative, meaning the calibration was never successfully
        refined.
    """
    if status < 0:
        raise RuntimeError(
            "Calibration status is {}, indicating it was never successfully refined "
            "(negative status codes are only produced by an optimizer that never converged, "
            "or by the -1 sentinel set before any refinement has run). "
            "Refusing to apply this calibration to reduction.".format(status)
        )


def _check_wavelength(wavelength, calibration_file_name):
    """Refuse a wavelength reduction cannot apply: zero, negative or not a number (#1172, from #1098 on next)."""
    try:
        value = float(wavelength)
    except (TypeError, ValueError):
        value = float("nan")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"calibration {calibration_file_name} gives an unusable wavelength (Lambda = {wavelength!r}); "
            "it cannot be applied"
        )


def read_calibration_json_file(calibration_file_name, require_wavelength=True):
    """Import calibration file in json format

    Example:  input JSON
    {u'Lambda': 1.452,
    u'Rot_x': 0.0,
    u'Rot_y': 0.0,
    u'Rot_z': 0.0,
    u'Shift_x': 0.0,
    u'Shift_y': 0.0,
    u'Shift_z': 0.0,
    u'TTH_0': 0.0,
    u'Status': 3,
    u'error_Lambda': 1.0829782933282927e-07,
    u'error_Rot_x': -1.0,
    u'error_Rot_y': -1.0,
    u'error_Rot_z': -1.0,
    u'error_Shift_x': -1.0,
    u'error_Shift_y': -1.0,
    u'error_Shift_z': -1.0,
    u'error_TTH_0': -1.0}

    The 2theta offset may also be given under the legacy key ``two_theta_0`` (see
    :func:`check_calibration_dictionary`).

    Parameters
    ----------
    calibration_file_name
    require_wavelength : bool
        refuse a file without a usable wavelength: no ``Lambda``, or one that is zero, negative or not a number
        (#1172). Without it a missing ``Lambda`` is read as 0, and reduction would apply that wavelength.

    Returns
    -------
    ~tuple
        (DENEXDetectorShift, DENEXDetectorShift, float, float, int)
        detector position shifts as the calibration result,detector position shifts error from fitting
        status

    Raises
    ------
    ValueError
        If ``require_wavelength`` is True and the file has no usable wavelength

    """

    # Check input
    checkdatatypes.check_file_name(calibration_file_name, True, False, False, "Calibration JSON file")

    # Parse JSON file
    with open(calibration_file_name, "r") as calib_file:
        calib_dict = json.load(calib_file)
    if calib_dict is None:
        raise RuntimeError("Failed to load JSON calibration file {}".format(calibration_file_name))

    return calibration_from_dict(calib_dict, calibration_file_name, require_wavelength=require_wavelength)


def calibration_from_dict(calib_dict, calibration_file_name="", require_wavelength=True):
    """A calibration as read from its dictionary (the calibration JSON's keys)

    Parameters
    ----------
    calib_dict : dict
        ``Shift_x`` ... ``TTH_0``, ``Lambda``, their ``error_`` keys and ``Status``; the legacy
        ``two_theta_0`` is accepted (:func:`check_calibration_dictionary`)
    calibration_file_name : str
        where the dictionary came from, for the shift and for error messages
    require_wavelength : bool
        refuse a dictionary without a usable ``Lambda`` (#1172); see :func:`read_calibration_json_file`

    Returns
    -------
    ~tuple
        (DENEXDetectorShift, DENEXDetectorShift, float, float, int) as :func:`read_calibration_json_file`

    Raises
    ------
    ValueError
        If ``require_wavelength`` is True and the dictionary has no usable wavelength
    """
    # a calibration without its wavelength cannot be applied: reading it would give 0 (#1172)
    if require_wavelength:
        if "Lambda" not in calib_dict:
            raise ValueError(f"calibration {calibration_file_name} gives no wavelength (Lambda); it cannot be applied")
        _check_wavelength(calib_dict["Lambda"], calibration_file_name)
    # check for properly formated dictionary
    calib_dict = check_calibration_dictionary(dict(calib_dict))

    # Convert dictionary to DENEXDetectorShift
    try:
        shift = DENEXDetectorShift(
            shift_x=float(calib_dict["Shift_x"]),
            shift_y=float(calib_dict["Shift_y"]),
            shift_z=float(calib_dict["Shift_z"]),
            rotation_x=float(calib_dict["Rot_x"]),
            rotation_y=float(calib_dict["Rot_y"]),
            rotation_z=float(calib_dict["Rot_z"]),
            tth_0=float(calib_dict["TTH_0"]),
            calibration_file=calibration_file_name,
        )

    except KeyError as key_error:
        raise RuntimeError("Missing key parameter from JSON file {}: {}".format(calibration_file_name, key_error))

    # shift error
    try:
        shift_error = DENEXDetectorShift(
            shift_x=float(calib_dict["error_Shift_x"]),
            shift_y=float(calib_dict["error_Shift_y"]),
            shift_z=float(calib_dict["error_Shift_z"]),
            rotation_x=float(calib_dict["error_Rot_x"]),
            rotation_y=float(calib_dict["error_Rot_y"]),
            rotation_z=float(calib_dict["error_Rot_z"]),
            tth_0=float(calib_dict["error_TTH_0"]),
        )

    except KeyError as key_error:
        raise RuntimeError("Missing key parameter from JSON file {}: {}".format(calibration_file_name, key_error))

    # Wave length
    try:
        wave_length = calib_dict["Lambda"]
        wave_length_error = calib_dict["error_Lambda"]
    except KeyError as key_error:
        raise RuntimeError(
            "Missing wave length related parameter from JSON file {}: {}".format(calibration_file_name, key_error)
        )

    # Calibration status
    try:
        status = calib_dict["Status"]
    except KeyError as key_error:
        raise RuntimeError("Missing status parameter from JSON file {}: {}".format(calibration_file_name, key_error))

    return shift, shift_error, wave_length, wave_length_error, status


def import_calibration_ascii_file(geometry_file_name):
    """
    import geometry set up file
    arm = 0.95
    cal::arm = 0.
    cal::shiftx = 0.
    cal::shifty = 0.1
    :param geometry_file_name:
    :return: calibration instance
    """
    checkdatatypes.check_file_name(geometry_file_name, True, False, False, "Geometry configuration file in ASCII")

    # init output
    calibration_setup = DENEXDetectorShift(0, 0, 0, 0, 0, 0)

    calibration_file = open(geometry_file_name, "r")
    geom_lines = calibration_file.readlines()
    calibration_file.close()

    for line in geom_lines:
        line = line.strip()

        # skip empty or comment line
        if line == "" or line.startswith("#"):
            continue

        terms = line.replace("=", " ").split()
        config_name = terms[0].strip().lower()
        config_value = float(terms[1].strip())

        if config_name == "cal::shift_x":
            calibration_setup.center_shift_x = config_value
        elif config_name == "cal::shift_y":
            calibration_setup.center_shift_y = config_value
        elif config_name == "cal::arm":
            calibration_setup.arm_calibration = config_value
        elif config_name == "cal::rot_x":
            calibration_setup.rotation_x = config_value
        elif config_name == "cal::rot_y":
            calibration_setup.rotation_x = config_value
        elif config_name == "cal::rot_z":
            calibration_setup.rotation_z = config_value
        else:
            raise RuntimeError(
                "Instrument geometry setup item {} is not recognized and supported.".format(config_name)
            )

    return calibration_setup


def import_instrument_setup(instrument_ascii_file):
    """Import instrument file in ASCII format

    Example:
      # comment
      arm = xxx  meter
      rows = 2048
      columns = 2048
      pixel_size_x = 0.00
      pixel_size_y = 0.00

    Parameters
    ----------
    instrument_ascii_file : str
        instrument file in plain ASCII format

    Returns
    -------
    DENEXDetectorGeometry
        Instrument geometry setup for HB2B

    """
    checkdatatypes.check_file_name(instrument_ascii_file, False, True, False, "Instrument definition ASCII file")

    instr_file = open(instrument_ascii_file, "r")
    setup_lines = instr_file.readlines()
    instr_file.close()

    # Init
    arm_length = detector_rows = detector_columns = pixel_size_x = pixel_size_y = None

    # Parse each line
    for line in setup_lines:
        line = line.strip()

        # skip empty and comment
        if line == "" or line.startswith("#"):
            continue

        terms = line.replace("=", " ").split()
        arg_name = terms[0].strip().lower()
        arg_value = terms[1]

        if arg_name == "arm":
            arm_length = float(arg_value)
        elif arg_name == "rows":
            detector_rows = int(arg_value)
        elif arg_name == "columns":
            detector_columns = int(arg_value)
        elif arg_name == "pixel_size_x":
            pixel_size_x = float(arg_value)
        elif arg_name == "pixel_size_y":
            pixel_size_y = float(arg_value)
        else:
            raise RuntimeError("Argument {} is not recognized".format(arg_name))
    # END-FOR

    instrument = DENEXDetectorGeometry(
        num_rows=detector_rows,
        num_columns=detector_columns,
        pixel_size_x=pixel_size_x,
        pixel_size_y=pixel_size_y,
        arm_length=arm_length,
        calibrated=False,
    )

    return instrument


def write_calibration_to_json(
    shifts, shifts_error, wave_length, wave_lenngth_error, calibration_status, file_name=None
):
    """Write geometry and wave length calibration to a JSON file

    Parameters
    ----------

    Returns
    -------
    None
    """
    # Check inputs
    checkdatatypes.check_file_name(file_name, False, True, False, "Output JSON calibration file")
    assert isinstance(shifts, DENEXDetectorShift)
    assert isinstance(shifts_error, DENEXDetectorShift)

    # Create calibration dictionary
    calibration_dict = shifts.convert_to_dict()
    calibration_dict["Lambda"] = wave_length

    calibration_dict.update(shifts_error.convert_error_to_dict())
    calibration_dict["error_Lambda"] = wave_lenngth_error

    calibration_dict.update({"Status": calibration_status})

    for item in list(calibration_dict.keys()):
        calibration_dict[item] = float(calibration_dict[item])
    print("DICTIONARY:\n{}".format(calibration_dict))

    with open(file_name, "w") as outfile:
        json.dump(calibration_dict, outfile)
    print("[INFO] Calibration file is written to {}".format(file_name))
