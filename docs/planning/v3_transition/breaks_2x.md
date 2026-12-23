# How `next` (3.0) breaks 2.x (#1200)

A running document for epic #1176 and the basis of #1201. **Every PR that touches a legacy path adds a line.**

Written 2026-12-23, comparing `origin/main` (`d5f8da34`, v2.1.1 plus 8 commits) with `origin/next`
(`a0b23fd1`).

## Merged in `next`

### Files that are refused or read differently

- **Calibration file type.** Only `.json` and `.nxs` are accepted. `main` reads any other extension with the
  ASCII importer, which is removed.
- **Incomplete calibration.** Loading starting values from a file that lacks a parameter now asks
  "Continue with 0?" in the Load Calibration window, and `pyrs-calibration` stops. Reduction still reads
  missing shift parameters as 0, and only `Lambda` is required.
- **Calibration errors.** A parameter given without its error gets -1 (not refined).
- **NXstress files.** The layout changed (growable datasets, transformations, discriminator columns). A file
  written by `main` code from a test project did not read on `next`
  (`Mask array with shape (1024, 1024) is not acceptable`). `main` has no NXstress save in its windows.
- **NeXus `.nxs` calibration files** are new; `main` cannot read them. Export writes one beside the JSON.

### Refusals that are new

- **CombineRuns refuses mixed calibrations** (`CalibrationMismatchError`), and asks before combining
  different vanadium, mask or binning (#1063, #1068). Peak fitting's multi-file load and NXstress do not
  refuse this yet.
- **Workspace consistency.** Sample logs and reduced arrays must match the sub-runs and each other; a
  mismatch raises `RuntimeError` instead of being stored.

### Numbers that change

- **Error bars** use Poisson bin variance (#1109). Uncertainties fall where bins are sparse (HB2B_3489 Ni
  strain error 85 → 37 µε; strong peaks about 5 %). Fitted values move within their errors; intensities are
  unchanged. See "Poisson bin variance in reduction" in `docs/ground_truths.md`.
- **Detector calibration** holds 2θ₀ at 0 for a single run (#1090) and the GUI default is the ring-based
  method (#1077), so a new calibration need not reproduce a 2.x one.
- **The reworked reduction path** (`DetectorModel`) does **not** change numbers by itself: it was checked bit
  for bit. Later angle-conversion changes (#1052, #1058) are at rounding level (reduced HB2B_3510 identical).

### Commands, configuration and removed features

- `pyrs-calibration` now runs `pyrs.calibration.peakfit_driver`; `pyrs-pixel-calibration` is new.
- **Configuration overrides are checked at start-up.** An unknown key in a PyRS section, a wrong type, or an extension written
  with a leading dot (`.nxs`, the `main` default) stops PyRS. Write `nxs` and `h5`.
- **Pole figure ASCII export** is removed; only MTEX remains (DD-22).

## Pending in open PRs (not yet in `next`)

| Change | PR or issue |
|---|---|
| Saving project files refuses data without a known calibration. Files from before 3.0 open for viewing only | #1163 |
| Reduction refuses a differing L2, a missing or unmatched `mrot`, and mixed monochromators | #1163 |
| Saving into the input project file and append mode are removed | #1163 |
| Si511 becomes its own monochromator setting, with its own archive | #1163, #1136 |
| Manual Reduction picks the default calibration by monochromator, which can change results | #1136 |
| NXstress layout changes again: new detector transformation chain | #1132 |
| NXstress layout changes again: run numbers, peak tags | #1123 |
| One wavelength per NXstress entry; mixed calibrations refused when combining | #1140 (no PR) |
| Deprecations; in 3.1, `HidraProjectFile`, `.h5` and `nxstress.enable` are removed | #1199, #1207 |

No converter for 2.x project or calibration files is planned: data are re-reduced (#1176).

## Not a break against v2.1.1

These are on `next` but were also backported to `main`: refusal of an unusable `Lambda` (#1098, #1172; still
a break against v2.1.0 and earlier), ignoring non-finite samples in sub-run averages (#1164), reading `TTH_0`
(#1021), and strict peak-range files (#1147). Both branches require Python 3.13 or later and Mantid 7.0.
