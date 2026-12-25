"""
By-hand tool (not collected by pytest) for #1178: reduce one raw run with 2.x and with ``next`` and report
every difference between the two reduced project files: the diffraction patterns, the sub-run axis, the sample
logs, the wavelength, and everything else the files hold.

There is **no tolerance**: a value is ``identical`` only if it is exactly equal (NaN at the same place on both
sides counts as equal). Deciding which differences are acceptable is #1179 and #1203.

Workflow:

1. Each side's source is exported from git (``--old-ref``, ``--new-ref``) under ``WORK_DIR/source``, or an
   existing tree is given with ``--old-source`` / ``--new-source``.
2. ``compare_reduction_worker.py`` reduces the run once per side, with that tree on ``PYTHONPATH``, in the
   current environment, so only the code differs between the sides (not Mantid or numpy).
3. The two project files are read with h5py (neither side's reader is used) and compared, sub-run by sub-run.
4. ``<run>_comparison.csv`` holds one row per compared item; ``<run>_largest.csv`` and the terminal hold the
   largest differences of each category and where they are.
5. ``<run>_inputs.json`` records what was compared: each side's ref and commit, or its source tree and the
   sha256 of its ``pyrs/**/*.py``, the run, and the calibration, mask and vanadium files with their sha256. If
   one of those three files changes during the reductions, no table or record is written.

Example, from the repository root::

    pixi run python tests/scripts/compare_reduction.py --run HB2B_4971.nxs.h5 \\
        --calibration HB2B_4971.json --work-dir /tmp/compare

``/HFIR`` is only ever read; a ``--work-dir`` under it is refused.
"""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import click
import h5py
import numpy as np

WORKER = Path(__file__).with_name("compare_reduction_worker.py")
REPOSITORY = Path(__file__).resolve().parents[2]
REDUCED = "reduced diffraction data/"
LOGS = "raw data/logs/"
SUB_RUNS = LOGS + "sub-runs"
TWO_THETA = REDUCED + "2theta"
TEXT_LIMIT = 200
ARCHIVE = Path("/HFIR")
NAN_NOTE = "NaN on one side only at "


class Category(str, Enum):
    TWO_THETA = "two_theta"
    INTENSITY = "intensity"
    VARIANCE = "variance"  # the ``*_var`` datasets, which hold standard deviations
    SUB_RUNS = "sub_runs"
    SAMPLE_LOG = "sample_log"
    WAVELENGTH = "wavelength"
    OTHER = "other"


class Status(str, Enum):
    IDENTICAL = "identical"
    DIFFERS = "differs"
    ONLY_OLD = "only_old"
    ONLY_NEW = "only_new"
    SHAPE_MISMATCH = "shape_mismatch"
    TYPE_MISMATCH = "type_mismatch"
    SUB_RUNS_DIFFER = "sub_runs_differ"  # no value differs among what was compared, but not every sub-run was


@dataclass(frozen=True)
class Row:
    """One compared item: a dataset, an attribute, or one sub-run of a reduced pattern.

    ``sub_run``, ``index`` and ``two_theta`` say where the largest difference is (for a pattern row,
    ``sub_run`` is also the row's sub-run). They are None where the item has no such position, and the
    difference sizes are None where no finite numeric difference exists.
    """

    category: Category
    name: str
    status: Status
    sub_run: Optional[int] = None
    index: Optional[str] = None
    two_theta: Optional[float] = None
    n_compared: int = 0
    n_different: int = 0
    max_abs_diff: Optional[float] = None
    max_rel_diff: Optional[float] = None
    old_value: str = ""
    new_value: str = ""
    note: str = ""


def categorize(name: str) -> Category:
    """The category of a project file's dataset or ``path@attribute``.

    Args:
        name: path inside the file, without a leading slash.

    Returns:
        Category: what the item is.
    """
    path = name.split("@")[0]
    if path == SUB_RUNS:
        return Category.SUB_RUNS
    lowered = name.lower()
    if "wave length" in lowered or "wavelength" in lowered:
        return Category.WAVELENGTH
    if path.startswith(LOGS):
        return Category.SAMPLE_LOG
    if path == TWO_THETA:
        return Category.TWO_THETA
    if path.startswith(REDUCED):
        return Category.VARIANCE if path.endswith("_var") else Category.INTENSITY
    return Category.OTHER


def read_project_file(file_name: Path) -> Dict[str, np.ndarray]:
    """Every dataset, attribute, empty group and link of an HDF5 file, with strings decoded.

    Links are reported by their target and not followed.

    Args:
        file_name: the project file.

    Returns:
        dict: ``path`` for a dataset or a soft or external link, ``path/`` for an empty group and
        ``path@attribute`` for an attribute, to its value.
    """
    items: Dict[str, np.ndarray] = {}

    def decode(value: object) -> np.ndarray:
        array = np.asarray(value)
        if array.dtype.kind in "SO":
            text = [v.decode() if isinstance(v, bytes) else str(v) for v in array.ravel()]
            return np.array(text, dtype=str).reshape(array.shape)
        return array

    def walk(group: h5py.Group, prefix: str) -> None:
        for key, value in group.attrs.items():
            items[f"{prefix.rstrip('/')}@{key}"] = decode(value)
        for key in group:
            name = prefix + key
            link = group.get(key, getlink=True)
            if isinstance(link, h5py.SoftLink):
                items[name] = np.array(f"soft link -> {link.path}")
            elif isinstance(link, h5py.ExternalLink):
                items[name] = np.array(f"external link -> {link.filename}:{link.path}")
            elif isinstance(group[key], h5py.Group):
                if len(group[key]) == 0:
                    items[name + "/"] = np.array("empty group")
                walk(group[key], name + "/")
            else:
                for attribute, value in group[key].attrs.items():
                    items[f"{name}@{attribute}"] = decode(value)
                items[name] = decode(group[key][()])

    with h5py.File(file_name, "r") as handle:
        walk(handle, "")
    return items


def _text(value: object) -> str:
    text = str(value)
    return text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT] + "..."


def compare_arrays(
    name: str,
    old: np.ndarray,
    new: np.ndarray,
    *,
    sub_runs: Optional[np.ndarray] = None,
    two_theta: Optional[np.ndarray] = None,
) -> Row:
    """Compare two arrays exactly and locate the largest difference.

    Args:
        name: the item's path, which also gives its category.
        old: 2.x values.
        new: ``next`` values.
        sub_runs: sub-run numbers of the first axis, if the arrays have one.
        two_theta: 2theta of each element (same shape as ``old``), for a diffraction pattern.

    Returns:
        Row: status, how many elements differ, and the largest difference with its position.
    """
    category = categorize(name)
    if old.shape != new.shape:
        return Row(category, name, Status.SHAPE_MISMATCH, old_value=str(old.shape), new_value=str(new.shape))
    is_text = old.dtype.kind == "U"
    if is_text != (new.dtype.kind == "U"):
        return Row(category, name, Status.TYPE_MISMATCH, old_value=str(old.dtype), new_value=str(new.dtype))
    note = "" if is_text or old.dtype == new.dtype else f"dtype {old.dtype} -> {new.dtype}"

    old_1d, new_1d = np.atleast_1d(old), np.atleast_1d(new)
    different = old_1d != new_1d
    if not is_text:
        different &= ~(np.isnan(old_1d.astype(float)) & np.isnan(new_1d.astype(float)))
    n_different = int(np.count_nonzero(different))
    if n_different == 0:
        return Row(category, name, Status.IDENTICAL, n_compared=old.size, note=note)

    max_abs: Optional[float] = None
    max_rel: Optional[float] = None
    position = tuple(int(i) for i in np.argwhere(different)[0])
    if not is_text:
        a, b = old_1d.astype(float), new_1d.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            absolute = np.where(different, np.abs(b - a), np.nan)
            relative = absolute / np.maximum(np.abs(a), np.abs(b))
        n_nan = int(np.count_nonzero(different & (np.isnan(a) | np.isnan(b))))
        if n_nan:
            note = "; ".join(filter(None, [note, f"{NAN_NOTE}{n_nan} elements"]))
        if not np.all(np.isnan(absolute)):
            position = tuple(int(i) for i in np.unravel_index(np.nanargmax(absolute), absolute.shape))
            max_abs = float(absolute[position])
        if not np.all(np.isnan(relative)):
            max_rel = float(np.nanmax(relative))

    return Row(
        category,
        name,
        Status.DIFFERS,
        sub_run=None if sub_runs is None else int(sub_runs[position[0]]),
        index=",".join(str(i) for i in position),
        two_theta=None if two_theta is None else float(np.atleast_1d(two_theta)[position]),
        n_compared=old.size,
        n_different=n_different,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        old_value=_text(old_1d[position]),
        new_value=_text(new_1d[position]),
        note=note,
    )


def _sub_run_axis(items: Mapping[str, np.ndarray], side: str) -> np.ndarray:
    if SUB_RUNS not in items:
        raise ValueError(f"the {side} file has no '{SUB_RUNS}' dataset: not a reduced project file")
    axis = np.atleast_1d(items[SUB_RUNS])
    if len(np.unique(axis)) != len(axis):
        raise ValueError(f"the {side} file repeats sub-run numbers: {axis.tolist()}")
    return axis


def _per_sub_run(name: str, value: np.ndarray, axis: np.ndarray) -> bool:
    return "@" not in name and name.startswith((LOGS, REDUCED)) and value.ndim >= 1 and len(value) == len(axis)


def _describe_axis_difference(old_axis: np.ndarray, new_axis: np.ndarray) -> str:
    """Which sub-runs the sides do not share; empty if the axes are equal."""
    if np.array_equal(old_axis, new_axis):
        return ""
    only_old = np.setdiff1d(old_axis, new_axis).tolist()
    only_new = np.setdiff1d(new_axis, old_axis).tolist()
    if not (only_old or only_new):
        return "sub-run order differs"
    sides = [f"only in {side}: {missing}" for side, missing in (("old", only_old), ("new", only_new)) if missing]
    return "sub-runs " + ", ".join(sides)


def _flag_sub_runs(row: Row, difference: str) -> Row:
    """Add the sub-run axes' difference to a row, which then cannot read ``identical``."""
    if not difference:
        return row
    status = Status.SUB_RUNS_DIFFER if row.status is Status.IDENTICAL else row.status
    return replace(row, status=status, note="; ".join(filter(None, [row.note, difference])))


def _compare_pattern(
    name: str,
    *,
    old: np.ndarray,
    new: np.ndarray,
    old_two_theta: Optional[np.ndarray],
    old_axis: np.ndarray,
    new_axis: np.ndarray,
) -> List[Row]:
    """One row per sub-run of a reduced dataset, matching the sides by sub-run number."""
    rows = []
    if not (old_axis.size or new_axis.size):
        return [Row(categorize(name), name, Status.SUB_RUNS_DIFFER, note="no sub-runs: nothing compared")]
    for sub_run in np.union1d(old_axis, new_axis):
        i, j = np.flatnonzero(old_axis == sub_run), np.flatnonzero(new_axis == sub_run)
        if not (i.size and j.size):
            status = Status.ONLY_OLD if i.size else Status.ONLY_NEW
            rows.append(Row(categorize(name), name, status, sub_run=int(sub_run)))
            continue
        pattern = old[i[0]]
        angles = None if old_two_theta is None else old_two_theta[i[0]]
        row = compare_arrays(
            name,
            pattern,
            new[j[0]],
            two_theta=angles if angles is not None and angles.shape == pattern.shape else None,
        )
        rows.append(replace(row, sub_run=int(sub_run)))
    return rows


def compare_items(old: Mapping[str, np.ndarray], new: Mapping[str, np.ndarray]) -> List[Row]:
    """Compare the contents of two reduced project files.

    Sub-run dependent datasets are matched by sub-run number, so a missing sub-run does not shift the others.
    If the sub-run axes differ, or there is no sub-run to compare, no log or whole reduced dataset reads
    ``identical``.
    Attributes are reported only when they differ.

    Args:
        old: 2.x file, as :func:`read_project_file` returns it.
        new: ``next`` file.

    Returns:
        list: one :class:`Row` per dataset (per sub-run for reduced data), sorted by name.

    Raises:
        ValueError: if either side has no sub-run axis or repeats a sub-run number.
    """
    old_axis, new_axis = _sub_run_axis(old, "old"), _sub_run_axis(new, "new")
    _, old_index, new_index = np.intersect1d(old_axis, new_axis, return_indices=True)

    difference = _describe_axis_difference(old_axis, new_axis)

    rows: List[Row] = []
    for name in sorted(set(old) | set(new)):
        if name not in old or name not in new:
            status = Status.ONLY_OLD if name in old else Status.ONLY_NEW
            value = _text(old[name] if name in old else new[name])
            old_value, new_value = (value, "") if name in old else ("", value)
            rows.append(Row(categorize(name), name, status, old_value=old_value, new_value=new_value))
            continue
        a, b = old[name], new[name]
        per_sub_run = _per_sub_run(name, a, old_axis) and _per_sub_run(name, b, new_axis)
        if per_sub_run and name.startswith(REDUCED):
            rows.extend(
                _compare_pattern(
                    name, old=a, new=b, old_two_theta=old.get(TWO_THETA), old_axis=old_axis, new_axis=new_axis
                )
            )
        elif categorize(name) is Category.SUB_RUNS and "@" not in name:
            rows.append(_flag_sub_runs(compare_arrays(name, a, b), difference))
        else:
            sub_run_data = "@" not in name and name.startswith((LOGS, REDUCED)) and max(a.ndim, b.ndim) >= 1
            if per_sub_run:
                row = compare_arrays(name, a[old_index], b[new_index], sub_runs=old_axis[old_index])
            else:
                row = compare_arrays(name, a, b)
            if sub_run_data:
                row = _flag_sub_runs(row, difference)
                if per_sub_run and not old_index.size:
                    row = replace(
                        row, status=Status.SUB_RUNS_DIFFER, note=f"{difference or 'no sub-runs'}: nothing compared"
                    )
            if "@" not in name or row.status is not Status.IDENTICAL:
                rows.append(row)
    return rows


def _size_rank(row: Row) -> float:
    if row.status is Status.SUB_RUNS_DIFFER:  # no value differs: must not push out rows where one does
        return -1.0
    return float("inf") if row.max_abs_diff is None else row.max_abs_diff


def largest_differences(rows: Sequence[Row], *, top: int) -> List[Row]:
    """The rows that are not identical, at most ``top`` per category.

    Within a category, rows without a numeric size (missing, mismatched, text) come first, so that they are
    never pushed out by numeric ones; then by the largest absolute difference; rows that differ only in
    which sub-runs were compared come last.

    Args:
        rows: all compared rows.
        top: how many to keep per category.

    Returns:
        list: the kept rows, grouped by category.
    """
    kept: List[Row] = []
    for category in Category:
        different = [r for r in rows if r.category is category and r.status is not Status.IDENTICAL]
        different.sort(key=_size_rank, reverse=True)
        kept.extend(different[:top])
    return kept


def write_csv(file_name: Path, rows: Sequence[Row]) -> None:
    """Write rows as CSV; None becomes an empty cell and numbers keep full precision.

    Args:
        file_name: output file.
        rows: the rows.
    """
    with open(file_name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Row)])
        writer.writeheader()
        for row in rows:
            record = asdict(row)
            record.update(category=row.category.value, status=row.status.value)
            writer.writerow(record)


def summarize(rows: Sequence[Row]) -> str:
    """A text summary: per category, how many rows differ and where the largest difference is.

    Args:
        rows: all compared rows.

    Returns:
        str: one or two lines per category.
    """
    lines = []
    for category in Category:
        compared = [r for r in rows if r.category is category]
        different = [r for r in compared if r.status is not Status.IDENTICAL]
        lines.append(f"{category.value}: {len(different)} of {len(compared)} rows differ")
        numeric = [r for r in different if r.max_abs_diff is not None]
        if numeric:
            worst = max(numeric, key=lambda r: r.max_abs_diff or 0.0)
            where = f"{worst.name}, sub-run {worst.sub_run}, index {worst.index}, 2theta {worst.two_theta}"
            relative = max((r.max_rel_diff for r in numeric if r.max_rel_diff is not None), default=None)
            lines.append(
                f"    largest |difference| {worst.max_abs_diff:.6g} ({worst.old_value} -> {worst.new_value}) "
                f"at {where}; largest relative {'n/a' if relative is None else format(relative, '.6g')}"
            )
        others = sorted({f"{r.name} [{r.status.value}]" for r in different if r.max_abs_diff is None})
        if others:
            lines.append("    without a numeric size: " + ", ".join(others))
        nan_counts: Dict[str, int] = {}
        for r in different:
            if NAN_NOTE in r.note:
                count = int(r.note.split(NAN_NOTE)[1].split()[0])
                nan_counts[r.name] = nan_counts.get(r.name, 0) + count
        lines.extend(f"    {NAN_NOTE}{count} elements of {name}" for name, count in nan_counts.items())
        if category is Category.SUB_RUNS:
            lines.extend(f"    {r.note}" for r in different if r.note)
    return "\n".join(lines)


def export_source(ref: str, *, destination: Path) -> Tuple[Path, str]:
    """Export a git ref's tree (without touching this checkout) and return it with its commit.

    Args:
        ref: e.g. ``origin/main``.
        destination: folder that receives one sub-folder per commit, reused if already complete.

    Returns:
        tuple: the source tree and the commit hash.
    """
    git = ["git", "-C", str(REPOSITORY)]
    commit = subprocess.run(
        [*git, "rev-parse", "--verify", f"{ref}^{{commit}}"], check=True, capture_output=True, text=True
    ).stdout.strip()
    tree = destination / commit[:12]
    complete = tree / ".exported"
    if not complete.exists():
        archive = subprocess.run([*git, "archive", commit, "pyrs"], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tree, filter="data")
        complete.touch()
    return tree, commit


def describe_file(file_name: Optional[Path]) -> Optional[Dict[str, str]]:
    """The record of one input file: where it is and what it holds.

    Args:
        file_name: an input file, or None where the reduction was given none.

    Returns:
        dict: ``path`` and ``sha256``, or None if there is no file.
    """
    if file_name is None:
        return None
    with open(file_name, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(file_name.resolve()), "sha256": digest}


def hash_source(tree: Path) -> str:
    """A content hash of a source tree's Python files, which needs no git.

    Args:
        tree: folder holding the ``pyrs`` package.

    Returns:
        str: sha256 over each ``pyrs/**/*.py`` file's path in the tree and content, in path order.
    """
    digest = hashlib.sha256()
    for file_name in sorted(tree.glob("pyrs/**/*.py")):
        content = hashlib.sha256(file_name.read_bytes()).hexdigest()
        digest.update(f"{file_name.relative_to(tree).as_posix()}\0{content}\n".encode())
    return digest.hexdigest()


def reduce_side(
    source_root: Path,
    *,
    run_file: Path,
    calibration: Path,
    mask: Optional[Path],
    vanadium: Optional[Path],
    output_dir: Path,
) -> Path:
    """Reduce the run with one source tree, in a separate process.

    Args:
        source_root: tree holding the ``pyrs`` package to use.
        run_file: raw NeXus run.
        calibration: calibration file.
        mask: Mantid mask XML, or None for no mask.
        vanadium: reduced vanadium project file, or None for no vanadium.
        output_dir: receives ``reduced.h5``.

    Returns:
        Path: the reduced project file.

    Raises:
        RuntimeError: if the reduction fails (its output is on the terminal).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "reduced.h5"
    output.unlink(missing_ok=True)  # a failed reduction must not leave an earlier result to be compared
    command = [sys.executable, str(WORKER), "--source-root", str(source_root), "--run", str(run_file)]
    command += ["--calibration", str(calibration), "--output-dir", str(output_dir), "--output-name", output.name]
    if mask is not None:
        command += ["--mask", str(mask)]
    if vanadium is not None:
        command += ["--vanadium", str(vanadium)]
    environment = dict(
        os.environ,
        PYTHONPATH=str(source_root),
        PYTHONDONTWRITEBYTECODE="1",  # the source tree may be somewhere that must not be written
        MPLBACKEND="Agg",
        QT_QPA_PLATFORM="offscreen",
    )
    result = subprocess.run(command, cwd=output_dir, env=environment)
    if result.returncode != 0 or not output.exists():
        raise RuntimeError(f"reduction with {source_root} failed with exit code {result.returncode}")
    return output


@click.command()
@click.option("--run", "run_file", type=click.Path(path_type=Path, exists=True), required=True, help="Raw NeXus run.")
@click.option("--calibration", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--mask", type=click.Path(path_type=Path, exists=True), help="Mantid mask XML.")
@click.option("--vanadium", type=click.Path(path_type=Path, exists=True), help="Reduced vanadium project file.")
@click.option("--work-dir", type=click.Path(path_type=Path), required=True, help="Outputs; never under /HFIR.")
@click.option("--old-ref", default="origin/main", show_default=True, help="Git ref of 2.x.")
@click.option("--new-ref", default="origin/next", show_default=True, help="Git ref of next.")
@click.option("--old-source", type=click.Path(path_type=Path, exists=True), help="Use this tree, not --old-ref.")
@click.option("--new-source", type=click.Path(path_type=Path, exists=True), help="Use this tree, not --new-ref.")
@click.option("--top", type=click.IntRange(min=1), default=10, show_default=True, help="Largest per category.")
def main(
    *,
    run_file: Path,
    calibration: Path,
    mask: Optional[Path],
    vanadium: Optional[Path],
    work_dir: Path,
    old_ref: str,
    new_ref: str,
    old_source: Optional[Path],
    new_source: Optional[Path],
    top: int,
) -> None:
    """Reduce RUN with 2.x and with next, and report every difference."""
    archives = (ARCHIVE, ARCHIVE.resolve())
    if any(path.is_relative_to(a) for path in (Path(os.path.abspath(work_dir)), work_dir.resolve()) for a in archives):
        raise click.BadParameter(f"{ARCHIVE} is read-only, got {work_dir}", param_hint="--work-dir")
    work_dir = work_dir.resolve()
    run_name = run_file.name.split(".")[0]
    run_dir = work_dir / run_name
    table = run_dir / f"{run_name}_comparison.csv"
    largest = run_dir / f"{run_name}_largest.csv"
    record = run_dir / f"{run_name}_inputs.json"
    for stale in (table, largest, record):  # a failed rerun must not leave an earlier run's outputs
        stale.unlink(missing_ok=True)

    # hashed before reducing, so that the record holds what the reductions were given
    files = {"calibration": calibration, "mask": mask, "vanadium": vanadium}
    hashed = {name: describe_file(path) for name, path in files.items()}
    inputs: Dict[str, object] = {"run": str(run_file.resolve()), **hashed}
    outputs = []
    for side, ref, source in (("old", old_ref, old_source), ("new", new_ref, new_source)):
        if source is None:
            tree, commit = export_source(ref, destination=work_dir / "source")
            click.echo(f"{side}: {ref} at {commit}")
            inputs[side] = {"ref": ref, "commit": commit}
        else:
            tree = source.resolve()
            click.echo(f"{side}: source tree {tree}")
            inputs[side] = {"source_tree": str(tree), "pyrs_sha256": hash_source(tree)}
        outputs.append(
            reduce_side(
                tree,
                run_file=run_file.resolve(),
                calibration=calibration.resolve(),
                mask=None if mask is None else mask.resolve(),
                vanadium=None if vanadium is None else vanadium.resolve(),
                output_dir=run_dir / side,
            )
        )

    changed = [str(path) for name, path in files.items() if describe_file(path) != hashed[name]]
    if changed:
        raise RuntimeError(f"changed during the reductions, so the sides may differ in their inputs: {changed}")
    rows = compare_items(read_project_file(outputs[0]), read_project_file(outputs[1]))
    write_csv(table, rows)
    write_csv(largest, largest_differences(rows, top=top))
    record.write_text(json.dumps(inputs, indent=2) + "\n")
    click.echo(summarize(rows))
    click.echo(f"table: {table}\nlargest differences: {largest}\ninputs: {record}")


if __name__ == "__main__":
    main()
