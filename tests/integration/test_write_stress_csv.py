import pytest
from os import remove
import pandas as pd
from pandas.testing import assert_frame_equal

from pyrs.dataobjects.fields import StressField
from pyrs.dataobjects.fields import StrainField
from pyrs.core.stress_facade import StressFacade
from pyrs.core.summary_generator_stress import SummaryGeneratorStress
from tests.util.project_file_helpers import write_strain_project


def compare_csv(file1, file2):
    df1 = pd.read_csv(file1, comment="#")
    df2 = pd.read_csv(file2, comment="#")

    assert_frame_equal(df1, df2, check_exact=False, rtol=1e-5)


# test_write_csv_empty_strain_filenames and test_write_csv_none_stress moved to
# tests/unit/pyrs/core/test_summary_generator_stress.py.  Both build their strains
# from in-memory PeakCollectionLite objects and only assert that
# SummaryGeneratorStress.__init__ rejects bad input, so they read no project file
# and do not belong in the `integration` tier.


def _synthetic(tmp_path, test_data_dir: str, run: int) -> str:
    """A project file with run `run`'s sample positions, a synthetic `peak0` and a calibration record (#1141)."""
    return str(
        write_strain_project(
            tmp_path / f"HB2B_{run}.h5", positions_from=f"{test_data_dir}/HB2B_{run}.h5", peak_tags={"peak0": 1.0}
        )
    )


@pytest.mark.integration
def test_write_csv_incorrect_filename(tmp_path, test_data_dir: str):
    """A summary file name without the .csv extension is refused: only that, not loading the strains, may raise"""
    # Arrange
    project = _synthetic(tmp_path, test_data_dir, 1320)
    stress = StressField(StrainField(project), StrainField(project), StrainField(project), 200, 0.3)

    # Act / Assert
    with pytest.raises(RuntimeError) as exception_info:
        SummaryGeneratorStress("not_csv", stress)
    assert "File name must end with extension " in str(exception_info.value)


# the gold CSVs were made from the historic HB2B_1320.h5, which records no calibration: stress/strain analysis refuses
# it (#1141) until run 1320 is re-reduced and the gold files regenerated (#1148)
WAITS_FOR_RUN_1320 = pytest.mark.xfail(
    raises=RuntimeError, strict=True, reason="HB2B_1320.h5 records no calibration; re-reduced in #1148"
)


EXPECTED_FILE_SUMMARY_CSV_1320 = "tests/data/HB2B_StressStrain_peak0_Summary_expected_1320.csv"


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320, 1320], EXPECTED_FILE_SUMMARY_CSV_1320)],
    ids=["HB2B_1320_SUMMARY_CSV"],
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_summary_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[0]))
    sample22 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[1]))
    sample33 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[2]))

    stress = StressField(sample11, sample22, sample33, 200, 0.3)
    stress_facade = StressFacade(stress)

    stress_csv_filename = "HB2B_StressStrain_peak0_Summary.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress_facade)
    stress_csv.write_summary_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


EXPECTED_FILE_SUMMARY_CSV_1320_33Calculated = (
    "tests/data/HB2B_StressStrain_peak0_Summary_expected_1320_33InPlaneStrain.csv"
)


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320], EXPECTED_FILE_SUMMARY_CSV_1320_33Calculated)],
    ids=["HB2B_1320_SUMMARY_CSV_33INPLAINSTRAIN"],
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_summary_33calculated_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[0]) + ".h5")
    sample22 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[1]) + ".h5")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-strain")  # type: ignore

    stress_csv_filename = "HB2B_StressStrain_peak0_Summary_33InPlaneStrain.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress)
    stress_csv.write_summary_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


EXPECTED_FILE_SUMMARY_CSV_1320_33Calculated = (
    "tests/data/HB2B_StressStrain_peak0_Summary_expected_1320_33InPlaneStress.csv"
)


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320], EXPECTED_FILE_SUMMARY_CSV_1320_33Calculated)],
    ids=["HB2B_1320_SUMMARY_CSV_33INPLAINSTRESS"],
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_summary_33inplanestress_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[0]) + ".h5")
    sample22 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[1]) + ".h5")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-stress")  # type: ignore

    stress_csv_filename = "HB2B_StressStrain_peak0_Summary_33InPlaneStress.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress)
    stress_csv.write_summary_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


@pytest.mark.integration
def test_write_summary_33calculated_nan_csv(tmp_path, test_data_dir: str):
    sample11 = StrainField(_synthetic(tmp_path, test_data_dir, 1331), peak_tag="peak0")
    sample22 = StrainField(_synthetic(tmp_path, test_data_dir, 1332), peak_tag="peak0")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-strain")  # type: ignore
    stress_facade = StressFacade(stress)

    stress_csv_filename = "HB2B_StressStrain_peak0_Summary_33Calculated_1331_1332.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress_facade)
    stress_csv.write_summary_csv()

    # cleanup
    remove(stress_csv_filename)


EXPECTED_FILE_FULL_CSV_1320 = "tests/data/HB2B_StressStrain_peak0_Full_expected_1320.csv"


@pytest.mark.parametrize(
    "project_tags, expected_file", [([1320, 1320, 1320], EXPECTED_FILE_FULL_CSV_1320)], ids=["HB2B_1320_FULL_CSV"]
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_full_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[0]))
    sample22 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[1]))
    sample33 = StrainField(test_data_dir + "/HB2B_{}.h5".format(project_tags[2]))

    stress = StressField(sample11, sample22, sample33, 200, 0.3)
    stress_facade = StressFacade(stress)

    stress_csv_filename = "HB2B_StressStrain_peak0_Full.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress_facade)
    stress_csv.write_full_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


EXPECTED_FILE_FULL_CSV_1320_33Calculated = "tests/data/HB2B_StressStrain_peak0_Full_expected_1320_33InPlainStrain.csv"


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320], EXPECTED_FILE_FULL_CSV_1320_33Calculated)],
    ids=["HB2B_1320_FULL_CSV_33Calculated"],
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_full_33calculated_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[0]) + ".h5")
    sample22 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[1]) + ".h5")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-strain")  # type: ignore

    stress_csv_filename = "HB2B_StressStrain_peak0_Full_33InPlainStrain.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress)
    stress_csv.write_full_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


EXPECTED_FILE_FULL_CSV_1320_33Calculated = "tests/data/HB2B_StressStrain_peak0_Full_expected_1320_33InPlainStress.csv"


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320], EXPECTED_FILE_FULL_CSV_1320_33Calculated)],
    ids=["HB2B_1320_FULL_CSV_33INPLAINSTRESS"],
)
@pytest.mark.integration
@WAITS_FOR_RUN_1320
def test_write_full_33inplanestress_csv(test_data_dir: str, project_tags: str, expected_file: str):
    sample11 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[0]) + ".h5")
    sample22 = StrainField(test_data_dir + "/HB2B_" + str(project_tags[1]) + ".h5")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-stress")  # type: ignore

    stress_csv_filename = "HB2B_StressStrain_peak0_Full_33InPlainStress.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress)
    stress_csv.write_full_csv()

    compare_csv(stress_csv_filename, expected_file)

    # cleanup
    remove(stress_csv_filename)


@pytest.mark.integration
def test_write_full_33calculated_nan_csv(tmp_path, test_data_dir: str):
    sample11 = StrainField(_synthetic(tmp_path, test_data_dir, 1331), peak_tag="peak0")
    sample22 = StrainField(_synthetic(tmp_path, test_data_dir, 1332), peak_tag="peak0")

    stress = StressField(sample11, sample22, None, 200, 0.3, stress_type="in-plane-strain")  # type: ignore
    stress_facade = StressFacade(stress)

    stress_csv_filename = "HB2B_StressStrain_peak0_Full_33Calculated_1331_1332.csv"
    stress_csv = SummaryGeneratorStress(stress_csv_filename, stress_facade)
    stress_csv.write_full_csv()

    # cleanup
    remove(stress_csv_filename)
