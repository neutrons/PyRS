# HidraProjectFile versus NXstress: gap analysis (#1183)

For epic #1176. The additions listed here are the input to #1184. Written 2026-12-23 against
`origin/next` at `a0b23fd1`; line numbers refer to that commit (still valid for the files cited at
`3f135b40`).

**Every decision below is a proposal for the owner. None is approved.** Each addition also needs its own
approval (#1184).

## How to read the tables

- `PF:n` is `pyrs/projectfile/file_object.py`, line `n`.
- `_x.py:n` and `NXstress.py:n` are in `pyrs/utilities/NXstress/`.
- **Status**: **Held** (NXstress stores it), **Partial**, **Missing**, **Unused** (no caller in `pyrs/`).
- **Proposal**: **Keep** (nothing to do), **Add**, **Change**, or **Drop**.
- **PR**: the open pull request the row depends on. #1123 is NXstress hookup phase 3 (head `0f12cd87`),
  #1132 the detector chain (`731b728e`), #1163 the applied-calibration record (`548ec8f2`). GitHub reports
  all three as conflicting with `next`, so their contents may still change.

Where a row says "round trip", it was checked by writing NXstress from a test project file and reading it
back (`tests/data/HB2B_1327_with_instrument.h5`, `HB2B_1599_texture_with_instrument.h5`, `HB2B_1017.h5`).

## Main gaps

1. **Peak results do not survive a round trip.** After write and read on `next` (`HB2B_1327` fixture), all 150
   points of each peak are marked excluded, chi2 is NaN, strain is NaN, the run number is 0, and d0 is only
   the first row's value (that last from the code; the fixture has one d0).
   #1123 restores the wavelength (so strain), run number and per-point d0. It restores neither chi2 nor the
   exclude flags.
2. **No record of which calibration was applied.** Of the calibration, NXstress holds only the seven shift
   values (transformations and a JSON note) and the wavelength: no errors, wavelength error, status, source,
   hash, file or history. #1132 adds the errors.
   Neither #1132 nor #1163 writes the source or hash to NXstress.
3. **No reduction settings, mask source, vanadium run, combine sources or PyRS version.**
4. **An entry cannot be updated.** `append` only adds new workspaces (`NXstress.py:649`, `:666`). Refitting
   means rewriting the whole file, so anything NXstress does not hold is lost at the next save.
5. **Less precision.** Diffractograms, their errors and counts are float32; the test project files hold
   float64. The 2θ axis stays float64.

## Data

| Item (project file) | NXstress today | Status | Proposal | PR |
|---|---|---|---|---|
| Raw counts per sub-run, `raw data/sub-runs/*/counts` (PF:566) | `input_data/detector_counts` (`_input_data.py:73`), float32; all workspaces must have counts or none | Held | Keep. Owner to accept float32 (exact for integers below 2^24) | |
| Converted, unreduced file (counts, logs, geometry, mask source) | A counts-only write and read back works (round trip, 3 sub-runs; mask source "not recorded" in the test file) | Partial | Use NXstress for it, adding the mask source (below) | #1163 (reduction no longer takes a project file) |
| Vanadium as a project file (`reduction_manager.load_vanadium`, which also takes `.nxs.h5`) | No reader takes an NXstress file as vanadium | Missing | Drop: take vanadium from `.nxs.h5` only | |
| Sub-run numbers, `raw data/logs/sub-runs` (PF:1729) | `scan_point` (`_sample.py:240`, `_input_data.py:74`, `_fit.py:510`) | Held | Keep | #1123 (run numbers for combined runs) |
| Run number, from the `run_number` log | Log is kept; peak collections read back `runnumber=0` (`_peaks.py:770`) | Partial | Keep; take #1123's `run_number` column | #1123 |
| Reduced 2θ, `reduced diffraction data/2theta` (PF:1607) | `two_theta` per diffractogram (`_fit.py:514`) | Held | Keep. Only masks with a diffractogram group are written | |
| Intensity per mask, including `eta_*` | `diffractogram` (`_fit.py:518`), float32; relative change up to 6e-8 (round trip) | Held | Owner to choose float32 or float64 | |
| `<mask>_var` | `diffractogram_errors` (`_fit.py:522`) | Held | Keep. Both files hold the **standard deviation**, not the variance, despite the names and the NXstress comment | |
| Sub-run labels of reduced data (DD-17) | `scan_point` labels every row | Held | Closes DD-17 for NXstress. A reduction of a subset of sub-runs must still be refused or given its own scan points | |

## Sample and logs

| Item | NXstress today | Status | Proposal | PR |
|---|---|---|---|---|
| All sample logs and units, `raw data/logs/*` (PF:587) | `sample_description/logs` (`_sample.py:306`) plus named fields (`:116`); no log name lost (round trip) | Held | Keep. #1184 tests values and units | |
| `vx`, `vy`, `vz` | Named fields, mm, float32 (`_sample.py:254`); **required** | Held | Keep; the test project files already hold float32 | |
| Sample name, chemical formula, temperature, stress field | `_sample.py:233`, `:263`, `:274`, `:302` | Held | Keep. Reading adds "chemical formula" and sample-name logs of `unknown` when there were none. A `stress field direction` log without a stress field is not stored | |

## Instrument, masks and calibration

| Item | NXstress today | Status | Proposal | PR |
|---|---|---|---|---|
| Instrument name | From configuration (`_instrument.py:66`) | Held | Keep | |
| Detector size, pixel size, L2 (PF:1099) | `detector_bank` (`_instrument.py:243`), `distance` (`:286`) | Held | Keep | #1132 (arm length from the L2 log) |
| Geometry absent from reduction output (#1181; DD-38 on #1163's branch) | NXstress cannot be written without it | Missing | Fix at the source (#1181) | #1123 disables "Save as NXstress" |
| `geometry setup/wave length/Calibrated` | Never read from the project file | Unused | Drop | |
| Wavelength, `monochromator setting/wave length` (PF:1526) | `monochromator/wavelength` per scan point (`_instrument.py:229`) | Held | Change to one value per entry (#1140). Its `calibrated` attribute means "a shift was applied", not "the wavelength was calibrated" | #1140 has no PR |
| Monochromator setting name | Only the `mrot` log | Missing | Add, with the calibration record | #1163 (`MonoSetting` in the record) |
| Detector shift, seven values | `transformations` (`_instrument.py:312`) and a JSON note (`:360`). A workspace loaded from a project file has no shift, so the **nominal** detector is written | Partial | Change: write the recorded calibration | #1132 |
| Calibration errors | None | Missing | Add | #1132 (`<name>_errors`, -1 = unknown) |
| Wavelength error, status | None | Missing | Add | #1163 defines them; no PR writes them to NXstress |
| L2 the reduction used | The instrument's arm length (`distance`), not the `L2` log reduction prefers | Partial | Change: write the L2 used | #1132 |
| Calibration source and content hash (`calibration_hash`) | None | Missing | Add; refuse a file without them (#1163 describes this as work for #1132, not in its current head) | #1163, #1132 |
| Calibration file name, SHA-256, format, dates, record errors and warnings, `calibration_json` (PF:29, PF:1139) | None | Missing | Add one `NXnote` holding the record as JSON; keep hash and source as separate fields | #1163 |
| Calibration history, `provenance_json` | None | Missing | Add, in the same note | |
| Vanadium run | None | Missing | Add | |
| Reduction settings: bins, 2θ and η ranges, mask id (PF:106) | None | Missing | Add an `NXprocess`/`NXnote` | |
| Mask source: source, file, SHA-256 (PF:1211) | None | Missing | Add, with the reduction settings | |
| Combine sources, `sources_json` | None | Missing | Add; write it from CombineRuns | #1123 (lists all raw files only) |
| `pyrs_version` | `program = "PyRS"`, no version (`_fit.py:659`) | Missing | Add the version to `program` | |
| Detector masks, default and named (PF:693) | `_instrument.py:649`, `:684`; peaks record their mask id | Held | Keep. With no default mask an all-ones mask is written (`:740`), so "none" and "all pixels" look the same | |
| Solid-angle mask (PF:766) | A 1-D float mask raises `NotImplementedError` (`_instrument.py:764`) | Unused | Drop | |
| Efficiency correction (PF:1574) | None | Unused | Drop | |
| `write_information` root attributes (PF:1596) | None | Unused | Drop | |

## Peaks

| Item (`peaks/<tag>`, PF:1389) | NXstress today | Status | Proposal | PR |
|---|---|---|---|---|
| Tag | Split into phase and (h, k, l) (`_peaks.py:147`); raises unless its longest digit run has 3n digits | Partial | Add: store the tag as given | #1123 (only for a tag it cannot split, or `000`: whole tag, hkl 000) |
| Peak profile and background, one per tag | One of each per entry (`_fit.py:67`, `:124`, `:284`, `:324`) | Partial | Owner decision: per peak, or require one per file | #1123 keeps one |
| Effective parameters and errors | Stored (`_fit.py:148` onwards); height unchanged within float32, intensity is rebuilt and agrees (round trip) | Held | Keep; test the rebuilt intensity error in #1184 | |
| Native parameters and errors | Not stored; only effective values come back | Missing | Owner decision: drop, or add | |
| `chi2` | Read as NaN (`_peaks.py:778`) | Missing | **Add** | not in #1123 |
| `exclude` | Not stored; because chi2 is NaN, every point reads back excluded | Missing | **Add**, with chi2 | not in #1123 |
| `d reference`, error | Written per row (`_peaks.py:397`); read from the first row only (`:760`) | Partial | Take #1123's per-row read | #1123 |
| Wavelength used for strain | Peaks read back NaN (`_peaks.py:768`), so strain is NaN | Partial | Take #1123 | #1123, #1140 |
| Sub-runs per peak | `peaks/scan_point` (`_peaks.py:191`) | Held | Keep | |

## Features NXstress does not replace by itself

Code that reads or writes project files today, and needs an NXstress path before #1207 removes them (peak
fitting, texture fitting and CombineRuns already have one, behind `nxstress.enable`):
reduction output (`powder_pattern.save_diffraction_data`), the NeXus converter, CombineRuns, peak and texture
fitting, the strain/stress viewer and `StrainField(filename=)`. The single-workspace viewers refuse an NXstress
file that holds several workspaces.

## Proposed additions for #1184

1. chi2 and exclude flags per peak and scan point.
2. Peak tag as given.
3. Calibration record: values, errors, wavelength and error, L2, monochromator, source, status, hash, then the
   file, history and warnings.
4. Reduction record: settings, mask source, vanadium run, combine sources, PyRS version.
5. Geometry and recorded calibration taken from the workspace, not the nominal detector (with #1132).
6. Read-back fixes in #1123: wavelength, run number, per-point d0.
7. One wavelength per entry (#1140).
8. If approved: float64 data, native peak parameters, per-peak profile and background, updating an entry.

## Decisions for the owner

1. float32 or float64 for diffractograms, their errors and counts.
2. Native peak parameters: drop or add.
3. One profile and background per file, or per peak.
4. Refit: rewrite the whole file, or allow replacing peaks in an entry.
5. The form of the calibration record, and which of #1132, #1163 or #1184 writes it.
6. NXstress as the converted (unreduced) file, or a different intermediate.
7. Drop vanadium-from-project-file, efficiency correction, solid-angle mask, `write_information` and the
   unread calibrated wavelength.
8. Whether an all-ones default mask may stand for "no mask".

## Not verified

- PR rows come from reading the PR code. Only #1123 was also run (peak round trip on `HB2B_1327`: run number
  and strain come back; chi2 and the exclude flags do not).
- Log values and units, several masks, and combined runs were not round-tripped.
- Refusals by #1163 on NXstress saves: its tests pin that NXstress saves do not check for a calibration yet.
