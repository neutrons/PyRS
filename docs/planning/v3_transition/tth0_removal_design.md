# Removing 2θ₀ (`TTH_0`) from the calibration: design and proposal (#1197)

Status: **proposal, nothing approved, no code changed.** Parent: #1176. Related: #1175, #1090, #1141 (PR #1163),
#1099 (PR #1132). Background: [ground_truths.md](../../ground_truths.md), "2θ₀ is a virtual swing" and
"2θ₀ held at 0 in single-run calibrations". Implementation is a separate issue (#1210), and each production change
needs its own approval.

## Proposal in short

- A calibration is **6 detector values** (Shift_x/y/z, Rot_x/y/z) and λ. 2θ₀ stops being a parameter anywhere.
- The only place 2θ₀ survives in 3.0 is the deprecated JSON reader, which **re-expresses** a stored nonzero value
  as shifts and rotations using the existing exact geometry (`DetectorModel.with_two_theta_0`). 3.1 removes it with
  the reader (#1206).
- No new or replacement parameter. Rot_y and Shift_x already carry 2θ₀'s share at one distance.

## Effect on results

| Stored 2θ₀ | Proposed handling | Pixel 2θ / η change |
|---|---|---|
| 0 (every single-run calibration since #1120) | drop the field | **none** |
| nonzero, run L2 = L2 used to convert | re-express | 2θ and η ≤ 8.5e-14° |
| nonzero, run L2 differs from it by 10 mm | re-express | 2θ up to 11.8 mdeg per degree of 2θ₀ (max seen 42 mdeg) |
| nonzero, value just dropped (**not proposed**) | ignore | 2θ moves by 0.98–1.00 × 2θ₀ |

How this was measured (worktree at `origin/next`, nominal 1024² detector, L = 0.985 m):

- **Zero:** `DetectorModel.lab_positions` with 2θ₀ = 0 is bit-identical to the same placement with the 2θ₀ term
  deleted, on every pixel at arm angles 0, 60, 90 and 120°, for `tests/data/HB2B_calib_latest.json`.
- **Nonzero:** 281 calibration JSON files on the development machine (test data and study outputs; 5 store 0, 276
  nonzero, −3.59 to +2.78°), compared on a 129² pixel grid at arm angles 60–120°. These are **not** production files,
  and many are repeats from studies.
- Dropping a value changes d by (δ/2)·cot θ: 1.39° is about 12 000 µε at 2θ = 90°.

Examples of the re-expression:

| File | 2θ₀ (°) | Rot_y (°) | Shift_x (mm) | Shift_z (mm) |
|---|---|---|---|---|
| `tests/data/calibration_tests/HB2B_3510_ring_reference.json` | 1.390 → 0 | 2.781 → 4.171 | −23.41 → −1.24 | −73.58 → −72.23 |
| `pyrs-live/tests/data/HB2B_Latest.json` | −0.165 → 0 | −2.002 → −2.166 | 4.24 → 1.57 | −56.05 → −55.95 |

The other rotations and Shift_y change by less than 0.03° and 0.7 mm in these two.

- After conversion |Rot_y| reaches 12.7° in one study file (a fit that was already unphysical, Shift_x = +49 mm).
  The ring stages allow ±10°, so such a file may not work as a refinement start (**unverified**).
- **Unverified:** the values in `/HFIR/HB2B/shared/CALIBRATION` (not mounted here). `main` and `qa` do not hold 2θ₀
  during refinement, so nonzero values should be expected. Run `tests/scripts/audit_calibration_tth0.py` there
  before implementing.
- **Unverified:** how far real runs' `L2` logs differ from the calibration's arm length.
- **Unverified:** that ring and FitCalibration refinements give bit-identical results after the removal. It is
  expected, because a held parameter is already excluded from the fit and adds 0 to the model. The implementation
  must show it on HB2B_3510 and 4971.

## What changes

### Model and refinement

- `DENEXDetectorShift`: remove `tth_0` / `two_theta_0` (`instrument_geometry.py`); `SHIFT_PARAMETERS` (#1163) has 6.
- `detector_model.py`: remove `two_theta += calibration.two_theta_0`, the `two_theta_0` transformation, and the 7th
  vector entry. `with_two_theta_0` shrinks to a one-way "express at 0" conversion used only by the legacy reader.
- Ring calibration (`pixel_refinement.py`, `pixel_pos_calibration.py`, `ring_driver.py`, `ring_rounds.py`): remove
  `TTH_0` from `PARAMETER_NAMES` and every stage, `hold_two_theta_0`, `set_two_theta_0`, `calibrate_tth0`, and the
  "held" provenance and report text. `calibrate_wave_shift` keeps what it refines today while held.
- `mantid_peakfit_calibration.py` (deprecated, #1195): the same removals.
- GUI and CLI: remove the `tth0` routine, the `TTH_0` table row and 2θ₀ in the result text. Keep the recipe name
  `wavelength_tth0` as an accepted alias while recipe files are deprecated.
- Tests that free 2θ₀ to demonstrate the degeneracy are removed; the measurements stay in `ground_truths.md`.

`reduce_hb2b_pyrs.py` needs no edit on `next`; reduction takes its placement from `DetectorModel`.

### Calibration files

| Format | Write | Read |
|---|---|---|
| JSON (deprecated, #1196) | no `TTH_0` / `error_TTH_0` | absent or 0: ignored. Nonzero `TTH_0` (or legacy `two_theta_0`): re-expressed, with a terminal message naming the file and value. Both keys and disagreeing: refused, as today |
| NeXus `.nxs` | chain without `two_theta_0` and `two_theta_0_errors` | exact-chain check follows; `.nxs` files with `two_theta_0` are refused and must be regenerated |

- NeXus needs no legacy reader: `main` has no `.nxs` calibration code.
- A 3.0 JSON without `TTH_0` still reduces correctly in 2.x, whose reader fills a missing value with 0.
- **Errors after a nonzero conversion:** set all six geometry errors to −2 (unknown). The stored errors belong to the
  old values and JSON has no covariance to transform them. λ and its error are unchanged.
- **L2 for the conversion:** the calibration's `geometry.arm_length`; if the file has no geometry, the instrument's
  nominal arm length. One file then always gives one set of values and one hash.

### Calibration hash (#1141 / PR #1163)

| | PR #1163 today | Proposed |
|---|---|---|
| Values and errors | 7 + 7, with `TTH_0` | 6 + 6 |
| λ and its error | yes | yes |
| L2 | yes | no (see below) |
| Monochromator name | yes | yes |

The [#1141 resolution of 2026-12-02](https://github.com/neutrons/PyRS/issues/1141) says neither 2θ₀ **nor L2** is
hashed. PR #1163, including its 12-08/09 review commits and its ground-truth entry, still hashes both (17 numbers),
and does not mention that resolution. The monochromator name (decided 12-09) is newer and stays.

**#1163 should change before it merges:**

1. Take 2θ₀ out of the record and hash. Otherwise 3.0 freezes a hash form that #1210 must break.
2. Do it together with the reader's re-expression. Dropping 2θ₀ from the hash alone would give two different
   geometries the same hash; refusing nonzero values alone would stop 2.x calibrations reducing.
3. `set_calibration_record`'s workspace-shift branch builds a shift from `SHIFT_PARAMETERS`; it must re-express a
   stored nonzero `TTH_0`, not skip it.
4. Settle L2 (decision 2).

Hashes written by development versions change. Those records then read as corrupt, which matches the existing "no
back-compatibility for 3.0 development files" rule; `tests/data/HB2B_1017.h5` must be regenerated.

### NeXus transformation chain (#1099 / PR #1132)

The new chain is: shift_x, shift_y, rotation_z, rotation_y, rotation_x, arm_length, shift_z, arm_rotation.

- The writer builds from `CALIBRATION_TRANSFORMATIONS`, so it follows the table, as does `shiftErrorFromNexus`.
- By hand in #1132: `instrumentFromNexus` reads `two_theta_0` by name, and the error default is `[-1.0] * 7`.
- A zero rotation is the identity, so external NeXus tools place pixels identically for 2θ₀ = 0.
- NXstress needs no legacy reader: #1132 already rejects files without the hash.

### Multi-monochromator offsets (#1090)

Nothing to migrate. The joint fit was dropped (2026-11-19), and each monochromator's own calibration already holds
2θ₀ = 0, with its offset inside Rot_y and Shift_x. Rot_y is therefore not a pure detector tilt; document that.
A future joint fit would have to reintroduce a parameter, which needs new approval.

### 2.x branches (#1175)

No numerical change on `main` or `qa`: they keep applying stored `TTH_0`. A deprecation warning, or holding 2θ₀
during 2.x refinement, would be a separate proposal.

## Order of work

1. Audit the production calibration directory.
2. Approve and land the model removal and legacy re-expression, in #1163 or in a small PR that #1163 builds on.
3. #1163 with the 6-value hash, then #1132 rebased with the shorter chain.
4. Calibration and GUI clean-up (#1210).
5. 3.1: remove the conversion with the JSON reader (#1206).

## Decisions for the project owner

| # | Decision | Recommendation |
|---|---|---|
| 1 | Remove 2θ₀ entirely, or only stop refining it (epic open question 4) | **Remove**, before the hash and layouts freeze |
| 2 | Hash L2? The 12-02 resolution says no; #1163 does | **Follow 12-02 (no L2)**, or record on #1141 that it is withdrawn |
| 3 | Nonzero 2θ₀ in a 2.x JSON: re-express, refuse (recalibrate), or keep applying | **Re-express** until 3.1. It is effectively a converter, against the epic's "no converter for 2.x calibrations"; if that rule wins, refuse. Never drop |
| 4 | Errors after re-expression | **−2** for the six geometry parameters |
| 5 | L2 used to re-express | **The calibration's arm length** (deterministic). The run's L2 is exact per run but gives L2-dependent values and hashes |
| 6 | Order relative to #1163 | **Change #1163 before merging** |
| 7 | Old `.nxs` calibrations containing `two_theta_0` | **Refuse**; regenerate |
| 8 | 2.x behaviour | **Unchanged** |
