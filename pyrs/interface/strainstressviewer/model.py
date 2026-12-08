import json
import traceback
import numpy as np
import pandas as pd
from pyrs.dataobjects.fields import StressField, StrainField, ScalarFieldSample
from pyrs.core.stress_facade import StressFacade
from pyrs.core.summary_generator_stress import SummaryGeneratorStress
from pyrs.projectfile import HidraProjectFile, HidraProjectFileMode  # type: ignore
from pyrs.core.workspaces import HidraWorkspace
from pyrs.utilities.restorable_property import restore
from pyrs.utilities.convertdatatypes import to_text
from qtpy.QtCore import Signal, QObject  # type:ignore


class Model(QObject):
    propertyUpdated = Signal(str)
    failureMsg = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self._e11 = []
        self._e11_strain = None
        self._e22 = []
        self._e22_strain = None
        self._e33 = []
        self._e33_strain = None
        self._e11_peaks = []
        self._e22_peaks = []
        self._e33_peaks = []
        self._peakTags = []
        self._selectedPeak = None
        self._stress = None
        self._stress_facade = None
        self._stressCase = None
        self._youngs_modulus = None
        self._poisson_ratio = None
        self._d0 = None

    def set_workspaces(self, name, filenames):
        setattr(self, name, filenames)

    @property
    def e11(self):
        return self._e11

    @e11.setter
    def e11(self, filename):
        self._load_direction("11", filename)
        self._peakTags = list(self._e11_peaks[0].keys()) if len(self._e11_peaks) > 0 else []
        self.propertyUpdated.emit("peakTags")

    @property
    def e11_peaks(self):
        return self._e11_peaks

    @property
    def e22(self):
        return self._e22

    @e22.setter
    def e22(self, filename):
        if self._load_direction("22", filename) and self._e22 and self.check_peak_for_direction("22"):
            self.create_strain("22")

    @property
    def e22_peaks(self):
        return self._e22_peaks

    @property
    def e33(self):
        return self._e33

    @e33.setter
    def e33(self, filename):
        if self._load_direction("33", filename) and self._e33 and self.check_peak_for_direction("33"):
            self.create_strain("33")

    @property
    def e33_peaks(self):
        return self._e33_peaks

    @property
    def peakTags(self):
        return self._peakTags

    @property
    def selectedPeak(self):
        return self._selectedPeak

    @selectedPeak.setter
    def selectedPeak(self, tag):
        self._selectedPeak = tag
        for direction in ("11", "22", "33"):
            if getattr(self, f"e{direction}") and self.check_peak_for_direction(f"{direction}"):
                self.create_strain(direction)
        self.propertyUpdated.emit("selectedPeak")

    @property
    def d0(self):
        if self.stress_facade:
            try:
                return self.stress_facade.d_reference
            except Exception as e:
                self.failureMsg.emit("Reference d spacings are different on different directions", str(e), None)
                return None, dict()

    @property
    def stress(self):
        return self._stress

    @stress.setter
    def stress(self, stress):
        self._stress = stress
        if stress is None:
            self._stress_facade = None
        else:
            self._stress_facade = StressFacade(stress)

    @property
    def stress_facade(self):
        return self._stress_facade

    def create_strain(self, direction):
        print(getattr(self, f"e{direction}"))
        strain_list = [
            StrainField(hidraworkspace=ws, peak_collection=peak[self.selectedPeak])
            for ws, peak in zip(getattr(self, f"e{direction}"), getattr(self, f"e{direction}_peaks"))
        ]
        if len(strain_list) == 1:
            setattr(self, f"_e{direction}_strain", strain_list[0])
        else:
            setattr(self, f"_e{direction}_strain", sum(strain_list[1:], strain_list[0]))

    def check_peak_for_direction(self, direction):
        for peak in getattr(self, f"e{direction}_peaks"):
            if self.selectedPeak not in peak:
                return False
        return True

    def validate_selection(self, direction):
        if not getattr(self, f"e{direction}"):
            return f"e{direction} file hasn't been loaded"

        if not self.e11:
            return "e11 is not loaded, the peak tags from this file will be used"

        if not self.e11_peaks:
            return "e11 contains no peaks, fit peaks first"

        if not self.check_peak_for_direction(f"{direction}"):
            return f"Peak {self.selectedPeak} is not in e{direction}"

    def get_parameter_field(self, plot_param, direction):
        if plot_param == "strain":
            return getattr(self, f"_e{direction}_strain")
        elif plot_param == "d-reference":
            return getattr(self, f"_e{direction}_strain").get_d_reference()
        elif plot_param == "dspacing-center":
            return getattr(self, f"_e{direction}_strain").get_dspacing_center()
        else:
            return getattr(self, f"_e{direction}_strain").get_effective_peak_parameter(plot_param)

    def get_field(self, direction, plot_param, stress_case):
        try:
            if plot_param == "stress":
                self.stress.select(direction)
                return self._stress
            elif plot_param == "strain" and direction == "33" and stress_case == "In-plane stress":
                return self.stress.strain33
            else:
                return self.get_parameter_field(plot_param, direction)
        except Exception as e:
            self.failureMsg.emit(
                f"Failed to generate field for parameter {plot_param} in direction {direction}",
                str(e),
                traceback.format_exc(),
            )

    def calculate_stress(self, stress_case, youngModulus, poissonsRatio, d0):
        build_stress = False
        if self.stress is None or stress_case != self._stressCase:
            build_stress = True

        if build_stress:
            self.stress = StressField(
                self._e11_strain,
                self._e22_strain,
                self._e33_strain if stress_case == "diagonal" else None,
                youngModulus,
                poissonsRatio,
                stress_case,
            )
        else:
            if youngModulus != self._youngs_modulus:
                self._stress.youngs_modulus = youngModulus
            if poissonsRatio != self._poisson_ratio:
                self._stress.poisson_ratio = poissonsRatio

        if d0 is not None and (self._d0 is None or self._d0 != d0):
            if len(d0) == 5:  # ScalarFieldSample case
                self.stress_facade.d_reference = ScalarFieldSample("d0", *d0)
            else:
                self.stress_facade.d_reference = d0

        # cache values to compare if they are changed
        self._stressCase = stress_case
        self._youngs_modulus = youngModulus
        self._poisson_ratio = poissonsRatio
        self._d0 = d0

    def validate_d0_grid_data(self, x_grid, y_grid, z_grid, d0_grid, d0e_grid, default_d0, default_d0e):
        # get stress facade values to validate d0
        n_decimals = 3
        stress = self.stress

        # convert to pandas df for joins
        stress_stacked = np.column_stack(
            (stress.x.round(n_decimals), stress.y.round(n_decimals), stress.z.round(n_decimals))
        )

        grid_stacked = np.column_stack(
            (x_grid.round(n_decimals), y_grid.round(n_decimals), z_grid.round(n_decimals), d0_grid, d0e_grid)
        )

        stress_df = pd.DataFrame(stress_stacked, columns=["x", "y", "z"])
        grid_df = pd.DataFrame(grid_stacked, columns=["x", "y", "z", "d0", "d0e"])

        # left join to show differences between dfs
        full_df = stress_df.merge(grid_df, on=["x", "y", "z"], how="left")

        # logic to find missing data after join
        if not (full_df["d0"].isnull().values.any() or full_df["d0e"].isnull().values.any()):
            full_df.loc[np.isnan(full_df["d0"]), "d0"] = default_d0
            full_df.loc[np.isnan(full_df["d0e"]), "d0e"] = default_d0e
            return (
                1,
                full_df["x"].to_numpy(),
                full_df["y"].to_numpy(),
                full_df["z"].to_numpy(),
                full_df["d0"].to_numpy(),
                full_df["d0e"].to_numpy(),
            )

        elif full_df["d0"].isnull().values.all() or full_df["d0e"].isnull().values.all():
            return -1, None, None, None, None, None
        else:
            full_df.loc[np.isnan(full_df["d0"]), "d0"] = default_d0
            full_df.loc[np.isnan(full_df["d0e"]), "d0e"] = default_d0e
            return (
                0,
                full_df["x"].to_numpy(),
                full_df["y"].to_numpy(),
                full_df["z"].to_numpy(),
                full_df["d0"].to_numpy(),
                full_df["d0e"].to_numpy(),
            )

    def write_stress_to_csv(self, filename, detailed):
        try:
            stress_csv = SummaryGeneratorStress(filename, self._stress)
            if detailed:
                stress_csv.write_full_csv()
            else:
                stress_csv.write_summary_csv()
        except Exception as e:
            self.failureMsg.emit("Failed to write csv", str(e), traceback.format_exc())

    def get_default_csv_filename(self):
        runs = [
            [peak_collection.runnumber for peak_collection in getattr(self._stress, f"strain{d}").peak_collections]
            for d in ("11", "22", "33")
        ]
        runnumbers = []
        for runs in runs:
            for runnumber in runs:
                if runnumber != -1:
                    runnumbers.append(str(runnumber))
        return "HB2B_{}_stress_grid_{}.csv".format("_".join(runnumbers), self.selectedPeak)

    def load_hidra_project_file(self, filename, direction):
        source_project = None
        try:
            source_project = HidraProjectFile(filename, mode=HidraProjectFileMode.READONLY)
            ws = HidraWorkspace(direction)
            # The workspace NAME has always carried the direction here, but `name` is
            # free text that other viewers use for other things. Record it on the
            # `direction` property too, which is what NXstress reads and restores.
            restore(ws, "direction", direction)
            ws.load_hidra_project(source_project, False, False)
            # stress/strain analysis needs data with a known calibration (#1141), reported as that rather than as a
            # file that may not be a project file
            try:
                ws.get_applied_calibration()
            except RuntimeError as refusal:
                self.failureMsg.emit(f"Cannot analyse {filename}: its calibration is not known", str(refusal), None)
                return None, dict()
            # The direction is the user's assertion about which file is which, made
            # in the file-selection UI. If the project itself records one and the two
            # disagree, one of them is wrong and neither this model nor the viewer
            # can tell which -- so say so rather than silently preferring either.
            # `ws.direction` would answer with the restored value above, so the log
            # is read directly.
            if "direction" in ws.sample_log_names:
                recorded = to_text(ws.get_sample_log_value("direction"))
                if recorded != direction:
                    raise ValueError(
                        f"This file records direction '{recorded}', but it was selected as the "
                        f"'{direction}' direction.\n"
                        "  Load it under the direction it records, or correct the file."
                    )
            peaks = dict()
            for peak in source_project.read_peak_tags():
                peaks[peak] = source_project.read_peak_parameters(peak)
            return ws, peaks
        except Exception as e:
            self.failureMsg.emit(
                f"Failed to load {filename}. Check that this is a Hidra Project File", str(e), traceback.format_exc()
            )
            return None, dict()
        finally:
            # Closed explicitly, as every other project-file load does, rather than
            # left to garbage collection; everything above reads eagerly.
            if source_project is not None:
                source_project.close()

    def load_hidra_project_files(self, filenames, direction):
        """Load `filenames` as one direction's workspaces and peaks.

        Returns:
            `(workspaces, peaks)`, or None if any file failed to load -- already
            reported through `failureMsg`. None rather than `([], [])`, which is
            also what loading no files at all returns.
        """
        # remove existing stress as it will need to be recreated
        self.stress = None

        workspaces = []
        peaks = []
        if isinstance(filenames, str):
            filenames = [filenames]
        for filename in filenames:
            ws, p = self.load_hidra_project_file(filename, direction)
            if ws is None:
                return None
            workspaces.append(ws)
            if p:
                peaks.append(p)

        return workspaces, peaks

    def _load_direction(self, direction, filenames) -> bool:
        """Load one direction, replacing everything held for it.

        There is no partially successful load: on any failure the direction is
        left empty -- workspaces, peaks and its cached strain -- rather than
        holding a strain from an earlier load, which a later stress calculation
        would silently use. The stress is cleared either way, since it derives
        from every direction.

        Returns:
            Whether the load succeeded.
        """
        loaded = self.load_hidra_project_files(filenames, direction)
        workspaces, peaks = loaded if loaded is not None else ([], [])
        setattr(self, f"_e{direction}", workspaces)
        setattr(self, f"_e{direction}_peaks", peaks)
        setattr(self, f"_e{direction}_strain", None)
        return loaded is not None

    def _clear(self) -> None:
        """Return the model's data to its freshly constructed state; signal connections are kept."""
        for direction in ("11", "22", "33"):
            setattr(self, f"_e{direction}", [])
            setattr(self, f"_e{direction}_peaks", [])
            setattr(self, f"_e{direction}_strain", None)
        self._peakTags = []
        self._selectedPeak = None
        self.stress = None
        self._stressCase = None
        self._youngs_modulus = None
        self._poisson_ratio = None
        self._d0 = None

    def get_filenames_for_direction(self, direction):
        return [w.hidra_project_file for w in getattr(self, f"e{direction}")]

    def to_json(self, filename):
        try:
            json_output = dict()
            json_output["stress_case"] = self._stressCase
            json_output["filenames_11"] = self.get_filenames_for_direction("11")
            json_output["filenames_22"] = self.get_filenames_for_direction("22")
            json_output["filenames_33"] = self.get_filenames_for_direction("33")
            json_output["peak_tag"] = self.selectedPeak
            json_output["youngs_modulus"] = self._youngs_modulus
            json_output["poisson_ratio"] = self._poisson_ratio
            if self._d0 is None:
                json_output["d0"] = None
            elif len(self._d0) == 5:  # ScalarFieldSample case
                json_output["d0"] = {
                    "d0": self._d0[0],
                    "d0_error": self._d0[1],
                    "vx": self._d0[2],
                    "vy": self._d0[3],
                    "vz": self._d0[4],
                }
            else:
                json_output["d0"] = {"d0": self._d0[0], "d0_error": self._d0[1]}

            with open(filename, "w") as f:
                json.dump(json_output, f)
        except Exception as e:
            self.failureMsg.emit(f"Failed save json file to {filename}", str(e), traceback.format_exc())

    def from_json(self, filename):
        with open(filename) as f:
            data = json.load(f)

        self._selectedPeak = data["peak_tag"]

        # A session restores whole or not at all: a failure in any direction leaves
        # the model empty, rather than computing stress from the directions that
        # did load -- or from a strain an earlier session left behind.
        for direction in ("11", "22", "33"):
            if not self._load_direction(direction, data[f"filenames_{direction}"]):
                self._restore_failed()
                return
            if getattr(self, f"e{direction}"):
                if not self.check_peak_for_direction(direction):
                    self.failureMsg.emit(
                        f"Failed to restore {filename}",
                        f"Peak {self.selectedPeak} is not in e{direction}.",
                        "",
                    )
                    self._restore_failed()
                    return
                self.create_strain(direction)
        self._peakTags = list(self._e11_peaks[0].keys()) if len(self._e11_peaks) > 0 else []
        self.propertyUpdated.emit("peakTags")

        d0_data = data["d0"]
        if d0_data is None:
            d0 = None
        elif len(d0_data) == 2:
            d0 = (d0_data["d0"], d0_data["d0_error"])
        else:
            d0 = (d0_data["d0"], d0_data["d0_error"], d0_data["vx"], d0_data["vy"], d0_data["vz"])

        self.calculate_stress(data["stress_case"], data["youngs_modulus"], data["poisson_ratio"], d0)

        self.propertyUpdated.emit("modelUpdated")

    def _restore_failed(self) -> None:
        self._clear()
        self.propertyUpdated.emit("peakTags")

    @property
    def modelUpdated(self):
        return self._stressCase, self.selectedPeak, self._youngs_modulus, self._poisson_ratio
