# Reference data for the pole-figure tests

One sample, measured on HB-2B as four pole figures: runs 6494 to 6497, the IN718 reflections {222}, {311}, {220}
and {200}. The sample is a slab, with the gauge center at vx 29.4, vy 19.75 and vz 1.65 mm. The reduced runs are not
stored here. The tests that need them skip unless `HIDRA_PF_TEST_DATA` names a folder that holds them.

## Files

| File | Made by | Checked by |
|---|---|---|
| `pole_figure_config.json` | Written by hand: the settings of the reference script's run (sample, beams, mount conventions, cutoff, prediction grid). | Read by the parity tests. |
| `pole_figure_<run>_<hkl>.csv` | The reference script (the HB-2B pole-figure script this code was ported from), run once on the four reduced runs with the config above. | `test_pole_figures_parity.py`, `test_pole_figures_hb2b_data.py`, `test_pole_figures_reference_csv.py` |
| `predicted_correction.csv` | The reference script's prediction, from the `predict` block of the config. | `test_pole_figures_parity.py` |
| `fitted_peaks.json` | This package's `measure_peaks` on the four full runs (window method, IN718 reflections). It holds omega and the summed peak's 2theta, FWHM and wavelength, so the parity tests run without the run files. See below. | `test_pole_figures_hb2b_data.py` compares it with the runs when they are present. |
| `mtex/` | The ODF step's reference values, made once with MTEX 7.2.0 from the four CSV files above and `mtex/odf_settings.json`. | `test_pole_figures_odf_reference.py` (needs pymtex) |

## Regenerating `fitted_peaks.json`

The file was written by the code below, run from the repository root. It gives the stored file byte for byte (with
LF line endings). Run it again only when a change to `read_run` or `measure_peaks` is meant to change these values.
The data test then shows the old and new values side by side.

```python
import json
import sys
from pathlib import Path

from pyrs.pole_figures.core.peaks import measure_peaks
from pyrs.pole_figures.core.phase import presets
from pyrs.pole_figures.core.runs import read_run

data = Path(sys.argv[1])  # the folder with HB2B_6494.h5 to HB2B_6497.h5
out = {}
for run in ("6494", "6495", "6496", "6497"):
    d = read_run(data / f"HB2B_{run}.h5")
    pk = measure_peaks(d, [(r.label, r.two_theta) for r in presets()["IN718 (fcc)"].reflections(d.wavelength_A)])[0]
    out[run] = {
        "hkl": pk.hkl,
        "omega": d.omega_median,
        "two_theta": pk.two_theta,
        "fwhm": pk.fwhm,
        "wavelength_A": d.wavelength_A,
    }
Path("fitted_peaks.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
```
