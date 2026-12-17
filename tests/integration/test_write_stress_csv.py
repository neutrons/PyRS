import pytest
from os import remove
import pandas as pd
from pandas.testing import assert_frame_equal

from pyrs.core.workspaces import HidraWorkspace
from pyrs.dataobjects.fields import StressField
from pyrs.dataobjects.fields import StrainField
from pyrs.core.stress_facade import StressFacade
from pyrs.core.summary_generator_stress import SummaryGeneratorStress
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore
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


def _historic_strain(test_data_dir: str, run: int) -> StrainField:
    """The strain of a historic project file's own fitted peaks, built in memory: the file records no calibration, so
    loading it for stress/strain analysis is refused (#1141), and stamping a record onto it would be untrue. The gold
    CSVs were made from these peaks, so they check the strain and stress numbers (#1163 review, ekapadi R6)."""
    path = f"{test_data_dir}/HB2B_{run}.h5"
    workspace = HidraWorkspace(f"HB2B_{run}")
    with HidraProjectFile(path, HidraProjectFileMode.READONLY) as project:
        workspace.load_hidra_project(project, load_raw_counts=False, load_reduced_diffraction=False)
        peaks = project.read_peak_parameters("peak0")
    return StrainField(filename=path, peak_collection=peaks, point_list=workspace.get_pointlist())


EXPECTED_FILE_SUMMARY_CSV_1320 = "tests/data/HB2B_StressStrain_peak0_Summary_expected_1320.csv"


@pytest.mark.parametrize(
    "project_tags, expected_file",
    [([1320, 1320, 1320], EXPECTED_FILE_SUMMARY_CSV_1320)],
    ids=["HB2B_1320_SUMMARY_CSV"],
)
@pytest.mark.integration
def test_write_summary_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])
    sample33 = _historic_strain(test_data_dir, project_tags[2])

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
def test_write_summary_33calculated_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])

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
def test_write_summary_33inplanestress_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])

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
def test_write_full_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])
    sample33 = _historic_strain(test_data_dir, project_tags[2])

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
def test_write_full_33calculated_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])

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
def test_write_full_33inplanestress_csv(test_data_dir: str, project_tags: list[int], expected_file: str):
    sample11 = _historic_strain(test_data_dir, project_tags[0])
    sample22 = _historic_strain(test_data_dir, project_tags[1])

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
