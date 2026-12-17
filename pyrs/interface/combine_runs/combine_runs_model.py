from pathlib import Path
from typing import Any, Dict, List, cast

from qtpy.QtCore import Signal, QObject  # type:ignore
from pyrs.core.workspaces import HidraWorkspace
from pyrs.calibration.provenance import file_record
from pyrs.projectfile import HidraProjectFile, save_project_file  # type: ignore
from pyrs.projectfile.file_object import combine_reduction_records
from pyrs.utilities.NXstress.NXstress import NXstress
from pyrs.interface.gui_helper import is_nxstress_path


class CombineRunsModel(QObject):
    propertyUpdated = Signal(str)
    failureMsg = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self._hidra_ws = None
        self._record = None  # the combined files' calibration record, for the exported file (#1063)
        self.warnings = []  # e.g. files whose calibration could not be checked

    def combine_project_files(self, project_files: List[str], accept_reduction_differences: bool = False) -> None:
        """Combine reduced project files, refusing files reduced with different calibrations (#1063).

        The files' calibration records are checked before anything is loaded: different calibrations
        raise :class:`CalibrationMismatchError`, and different vanadium runs, masks or binning (#1068)
        raise :class:`ReductionMismatchError` unless ``accept_reduction_differences`` (the user approved
        them); either way nothing is combined. Historic files without a record are combined, and
        :attr:`warnings` names them.
        """
        sources = []
        for file_name in project_files:
            project = HidraProjectFile(file_name)
            # a path is always given, so `file_record` never returns None here
            source = cast(Dict[str, Any], file_record(file_name))
            source["record"] = project.read_reduction_provenance()
            project.close()
            sources.append(source)
        # raises before anything is combined
        record = combine_reduction_records(sources, accept_reduction_differences=accept_reduction_differences)

        self._hidra_ws = HidraWorkspace("Combined Project Files")
        _project = HidraProjectFile(project_files[0])
        self._hidra_ws.load_hidra_project(_project, load_raw_counts=False, load_reduced_diffraction=True)
        _project.close()

        for project in project_files[1:]:
            _project = HidraProjectFile(project)
            self._hidra_ws.append_hidra_project(_project)
            _project.close()

        self._record = record
        self.warnings = ([record["warning"]] if record.get("warning") else []) + self._hidra_ws.calibration_mismatches

    def export_project_files(self, fileout: str) -> None:
        if is_nxstress_path(fileout):
            # The peak list is always `[[]]` for this viewer -- CombineRunsModel has
            # no PeakCollection concept, only merges/exports raw/reduced diffraction
            # data. That shape is supported rather than merely tolerated:
            # `_Peaks.init_group` and `_Fit.init_group` write a valid empty
            # PEAKS/FIT group, recording the writer's `UNDEFINED_PEAK_TAG` sentinel
            # as the fit model, and `NXstress._rejectFitModelMismatch` has a branch
            # for an entry carrying that sentinel -- such an entry cannot be
            # appended to, because it records no discriminator values for the rows
            # already in it.
            # not checked for a known calibration yet: #1132 writes and checks it in NXstress (the .h5 export below
            # refuses data without one, #1141)
            with NXstress(Path(fileout), "w") as nx:
                nx.write([self._hidra_ws], [[]])
            return

        # the combined data must carry one known calibration, checked before the file is created (#1141)
        applied = self._hidra_ws.get_applied_calibration()

        def write(project: HidraProjectFile) -> None:
            self._hidra_ws.save_experimental_data(
                project, sub_runs=self._hidra_ws._sample_logs.subruns, ignore_raw_counts=True
            )
            self._hidra_ws.save_reduced_diffraction_data(project)
            # which calibration the combined data carry (#1141), and from which files (#1063)
            project.write_reduction_provenance(applied_calibration=self._record, applied=applied)

        save_project_file(fileout, write, update_from=None)
