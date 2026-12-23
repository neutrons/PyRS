"""
Reduce one run with whichever PyRS source tree is on ``PYTHONPATH``; the worker of ``compare_reduction.py``.

It runs in its own process so that each side of the comparison imports its own ``pyrs``. It refuses to reduce
if the ``pyrs`` it imported is not the one in ``--source-root``.

Example (normally started by ``compare_reduction.py``)::

    PYTHONPATH=SOURCE pixi run python tests/scripts/compare_reduction_worker.py --source-root SOURCE \\
        --run HB2B_4971.nxs.h5 --calibration HB2B_4971.json --output-dir OUT
"""

from pathlib import Path
from typing import Optional

import click
import pyrs
from pyrs.interface.manual_reduction.pyrs_api import reduce_hidra_workflow


@click.command()
@click.option("--source-root", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--run", "run_file", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--calibration", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--mask", type=click.Path(path_type=Path, exists=True))
@click.option("--vanadium", type=click.Path(path_type=Path, exists=True))
@click.option("--output-dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--output-name", default="reduced.h5", show_default=True)
def main(
    *,
    source_root: Path,
    run_file: Path,
    calibration: Path,
    mask: Optional[Path],
    vanadium: Optional[Path],
    output_dir: Path,
    output_name: str,
) -> None:
    """Reduce one raw run to a project file, as autoreduction does (``reduce_hidra_workflow``)."""
    imported = Path(pyrs.__file__).resolve()
    if not imported.is_relative_to(source_root.resolve() / "pyrs"):
        raise click.ClickException(f"imported {imported}, not the pyrs of {source_root}")
    click.echo(f"pyrs imported from {imported}")

    reduce_hidra_workflow(
        str(run_file),
        str(output_dir),
        None,
        calibration=str(calibration),
        mask=None if mask is None else str(mask),
        vanadium_file=None if vanadium is None else str(vanadium),
        project_file_name=output_name,
    )


if __name__ == "__main__":
    main()
