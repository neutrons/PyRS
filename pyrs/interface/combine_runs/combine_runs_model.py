from pathlib import Path
from typing import Any, Dict, List, cast

from qtpy.QtCore import Signal, QObject  # type:ignore
from mantid.kernel import Logger
from pyrs.core.workspaces import HidraWorkspace
from pyrs.calibration.provenance import file_record
from pyrs.projectfile import HidraProjectFile  # type: ignore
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
        export_project = HidraProjectFile(fileout, "w")
        export_failed = False
        try:
            self._hidra_ws.save_experimental_data(
                export_project, sub_runs=self._hidra_ws._sample_logs.subruns, ignore_raw_counts=True
            )
            self._hidra_ws.save_reduced_diffraction_data(export_project)
            # which calibration the combined data carry (#1141), and from which files (#1063)
            export_project.write_reduction_provenance(applied_calibration=self._record, applied=applied)
        except BaseException as export_err:  # also an interrupt part-way through the writes
            export_failed = True
            # a partly written file must carry no calibration record (#1163 review)
            try:
                export_project.clear_reduction_provenance()
            except Exception as clear_err:  # the export's own error is the one to raise
                Logger("CombineRuns").error(
                    f"{fileout}: the export failed ({export_err!r}) and its calibration record could not be removed "
                    f"({clear_err!r}); do not use this file"
                )
            raise
        finally:
            # also when a write fails, so a retry can open the file; a failure to close must not hide the export's
            # own error
            try:
                export_project.close()
            except Exception as close_err:
                if not export_failed:
                    raise
                Logger("CombineRuns").error(f"{fileout}: the failed export's file could not be closed ({close_err!r})")
