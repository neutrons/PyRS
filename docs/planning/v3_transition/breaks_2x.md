# How `next` (3.0) breaks 2.x (#1200)

A running document for epic #1176 and the basis of #1201. **Every PR that touches a legacy path adds a line.**

Written 2026-12-23, comparing `origin/main` (`0ea8d686`, v2.1.1 plus 12 commits) with `origin/next`
(`3f135b40`).

## Merged in `next`

### Files that are refused or read differently

- **Calibration file type.** Only `.json` and `.nxs` are accepted. `main` hands any other extension to the
  ASCII importer, which never worked (#1051) and is removed.
- **Incomplete calibration.** Loading starting values from a file that lacks a parameter now asks
  "Continue with 0?" in the Load Calibration window, and `pyrs-calibration` stops. Reduction still reads
  missing shift parameters as 0 and still requires `Lambda` and `Status`.
- **Calibration errors** (looser than 2.x). A value given without its error now gets -1 (not refined);
  `main` accepts that for `TTH_0` only and refuses the others.
- **NXstress files.** The layout changed (growable datasets, transformations, discriminator columns).
  Two files written by `main` code with a default mask set read on `next` (values not compared). A `main` file
  written without a default mask reads on neither (`Mask array with shape (1024, 1024) is not acceptable`).
  Appending to a `main` file is refused (fixed-size datasets; from the code). `main` has no NXstress save in
  its windows.
- **NXstress Python API.** `write` takes a list of workspaces and a list of peak lists, and `read` returns
  lists. Writing into an existing file grows its last entry; `main` adds a new entry.
- **NeXus `.nxs` calibration files** are new; `main` cannot read them. Export writes one beside the JSON.

### Refusals that are new

- **CombineRuns refuses mixed calibrations** (`CalibrationMismatchError`), and asks before combining
  different vanadium, mask or binning (#1063, #1068). Peak fitting's multi-file load does not refuse this
  yet. NXstress compares only the detector shift a workspace holds (a project-file load holds none), not the
  wavelength or errors.
- **Workspace consistency.** Sample logs and reduced arrays must match the sub-runs and each other; a
  mismatch raises `RuntimeError` instead of being stored.

### Numbers that change

- **Error bars** use Poisson bin variance (#1109). Uncertainties fall where bins are sparse (HB2B_3489 Ni
  strain error 85 → 37 µε; strong peaks about 5 %). Fitted values move within their errors, with systematic
  shifts where the pseudo-Voigt misfits the peak (−5.7 µε mean on HB2B_5344, +27.6 µε on 3489 Ni).
  Intensities are unchanged. `FitCalibration` results change too (on HB2B_3510, rotations move well beyond
  their errors). See "Poisson bin variance in reduction" in `docs/ground_truths.md`.
- **Detector calibration** holds 2θ₀ at 0 for a single run (#1090) and the GUI default is the ring-based
  method (#1077), so a new calibration need not reproduce a 2.x one.
- **The reworked reduction path** (`DetectorModel`) does **not** change numbers by itself: it was checked bit
  for bit. A 2.x against `next` comparison of two runs (HB2B_4971 and 2246; no mask or vanadium) found
  identical intensities, sub-run axis, sample logs and wavelength, 2θ within 2.8e-14°, and the σ change
  above. See "Reduction comparison, 2.x against `next`" in `docs/ground_truths.md`.

### Commands, configuration and removed features

- `pyrs-calibration` now runs `pyrs.calibration.peakfit_driver`; `pyrs-pixel-calibration` is new.
- **Configuration overrides are checked at start-up.** An unknown key in a PyRS section, a wrong type, or an extension written
  with a leading dot (`.nxs`, the `main` default) stops PyRS. Write `nxs` and `h5`.
- **Pole figure ASCII export** is removed; only MTEX remains (DD-22).

## Pending in open PRs (not yet in `next`)

| Change | PR or issue |
|---|---|
| Saving project files and strain/stress analysis refuse data without a known calibration. Files from before 3.0 open for viewing only | #1163 |
| Reduction refuses a differing L2, a missing or unmatched `mrot`, and mixed monochromators | #1163 |
| Saving into the input project file and append mode are removed | #1163 |
| Si511 becomes its own monochromator setting, with its own archive | #1163, #1136 |
| Manual Reduction picks the default calibration by monochromator, which can change results | #1136 |
| NXstress layout changes again: new detector transformation chain | #1132 |
| NXstress layout changes again: run numbers, peak tags | #1123 |
| One wavelength per NXstress entry; mixed calibrations refused when combining | #1140 (no PR) |
| 3.0 drops 2θ₀ and refuses a calibration with a nonzero value, so it must be recalibrated. 2.x keeps applying it, and `next` still does until this lands. Comes after #1163, which keeps 2θ₀ | #1210 (no PR) |
| Deprecations; in 3.1, `HidraProjectFile`, `.h5` and `nxstress.enable` are removed | #1199, #1207 |

No converter for 2.x project or calibration files is planned: data are re-reduced (#1176).

## Not a break against v2.1.1

These are on `next` and also in v2.1.1: refusal of an unusable `Lambda` (#1098, #1172; still a break against
v2.1.0 and earlier), ignoring non-finite samples in sub-run averages (#1164), reading `TTH_0` (#1021), and
strict peak-range files (#1147). Both branches require Python 3.13 or later and Mantid 7.0.
