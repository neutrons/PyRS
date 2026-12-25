# Removing 2θ₀ (`TTH_0`) from the calibration in PyRS 3.0 (#1197)

Status: **decided 2026-12-23 (comments on #1197), not implemented.** Parent: #1176. Related: #1175, #1090,
#1141 (PR #1163), #1099 (PR #1132). Background: [ground_truths.md](../../ground_truths.md), "2θ₀ is a virtual
swing". Implementation is #1210, and each production change needs its own approval.

## Decisions

- **2.x** keeps applying 2θ₀.
- **3.0** drops 2θ₀ from the calibration: the NeXus calibration file, the applied-calibration record and its hash.
- **3.0 refuses to apply** a calibration whose 2θ₀ is not 0 (e.g. a 2.x JSON file), naming the file and value.
  It is not converted or ignored: calibrate again with 3.0.
- **L2 stays in the hash.** This replaces that part of the 2026-12-02 resolution on #1141.
- **Not in #1163**, which merges as it is, with 2θ₀ and L2 in the record and hash. The removal is a later 3.0
  change (#1210). Until it lands, `next` still applies a stored 2θ₀.

The removal changes the hash, so records written by 3.0 development builds before it will no longer read.
`tests/data/HB2B_1017.h5` as #1163 has it holds such a record and must be regenerated.

## Effect on results

| Stored 2θ₀ | 3.0 after the removal | Effect |
|---|---|---|
| 0 | applied | no change in pixel 2θ or η: the removed term adds 0 |
| nonzero | refused | no result; recalibrate with 3.0 (or reduce with 2.x) |

Ignoring a value instead would move 2θ by 0.98–1.00 × 2θ₀: 1.39° is about 12 000 µε at 2θ = 90°.

Which calibrations have a nonzero value:

- **`next`:** the ring and peak-fit calibrations hold 2θ₀ at 0 by default (#1090), so the calibrations they write
  by default have 2θ₀ = 0.
- **`main` and `qa`:** the `full`, `geometry`, `wavelength_tth0` and `tth0` routines refine it, and
  `scripts/pyrs_calibration.py` defaults to `full`. Expect nonzero values in 2.x files.
- **Production files** (`/HFIR/HB2B/shared/CALIBRATION`): **not checked**. `tests/scripts/audit_calibration_tth0.py`
  lists the files with a nonzero value, which are the ones 3.0 will refuse.

A 2.x against 3.0 comparison that uses one calibration file for both (epic #1176) cannot use a file with a
nonzero value once the removal lands.

## What has to change

- **Record and hash** (`pyrs/core/calibration.py`, from #1163): 6 values and 6 errors instead of 7 and 7. The hash
  is then those, the wavelength, its error, L2 and the monochromator setting.
- **Refusal:** on every route that applies a shift: a calibration file, a workspace shift, and a
  `DENEXDetectorShift` passed to reduction (including the lower-level path that builds no record).
- **Geometry** (`instrument_geometry.py`, `detector_model.py`): remove `two_theta_0` from the shift, the placement
  and the transformation table. `reduce_hb2b_pyrs.py` needs no edit on `next`: it takes its placement from
  `DetectorModel`.
- **NeXus calibration file** (`calibration_nexus.py`): the chain loses `two_theta_0` and `two_theta_0_errors`.
- **NXstress** (`NXstress/_instrument.py`): `two_theta_zero` on `next`, renamed `two_theta_0` by #1132; see open
  question 3.
- **Calibration and GUI clean-up:** `TTH_0` in `pixel_refinement.py`, `pixel_pos_calibration.py`, the ring driver
  and rounds, `mantid_peakfit_calibration.py`, the `tth0` routine and the `TTH_0` table row. With 2θ₀ held,
  `wavelength_tth0` refines Shift_x, Rot_y and λ; that must stay, whatever the routine is then called.

No new or replacement parameter: at one distance, Rot_y and Shift_x already carry 2θ₀'s share.

**Unfinished start:** branch `origin/wip/1210-drop-tth0` (record, hash and a refusal for files and records). It is
work in progress, on hold, with **failing tests and no review**. It does not touch the NeXus chain.

**Must be shown by the implementation:** ring and peak-fit refinements give the same results before and after on
HB2B_3510 and 4971. This is expected, because a held parameter is not fitted and adds 0 to the model.

## Open questions

1. **May a file with a nonzero 2θ₀ still start a refinement?** The #1090 code already does this while 2θ₀ is held:
   `set_calibration_array` (ring) and `_held_start` (peak-fit) re-express the start as the same detector at
   2θ₀ = 0, using `DetectorModel.with_two_theta_0` at the run's median L2. Keeping it means keeping that
   conversion; refusing means new runs start from another calibration. Facts for the choice:
   - At the L2 used to convert, pixel 2θ and η are unchanged (below 1e-12°).
   - At an L2 10 mm away, 2θ differs by up to about 11 mdeg per degree of 2θ₀ (HB2B_3510 reference file).
   - That file's 2θ₀ = 1.39° moves Rot_y from 2.78° to 4.17° and Shift_x from −23.4 to −1.2 mm. The conversion
     can give a Rot_y outside the ring stages' ±10°; whether such a start works is unverified.
2. **Old `.nxs` files with a 2θ₀ entry** (`two_theta_0` in calibration files `next` writes today; `two_theta_zero`,
   or `two_theta_0` after #1132, in NXstress files): refused outright, or read when the value is 0?
3. **Order relative to #1132**, which makes NXstress write the same chain: does #1132 merge with `two_theta_0` and
   the removal then change both, or is #1132 changed first?

Also not covered by the decision: whether 3.0 still writes `TTH_0 = 0` in its (deprecated) JSON. 2.x reads a JSON
without the key as 0.
