# PyRS 3.0: NXstress and NeXus calibration replace project files and JSON calibration

This is the plan and the body of the tracking epic. The child issues are drafted in [issues.md](issues.md).
Status: filed as the 3.0 tracking epic. Dates marked *(confirm)* are assumptions.

## Goal

Deploy PyRS 3.0 before the next HFIR cycle starts on **2 February 2027**, and run 3.0 reduction in parallel with
production during the current cycle, which ends on **19 December 2026**, so that 3.0 reaches production already
checked on real runs.

3.0 on `main` means:

- NXstress `.nxs` is the file reduction writes and every viewer and script reads. It replaces the project file
  (`HidraProjectFile`, `.h5`) entirely.
- The calibration is a `.nxs` NeXus file with a content hash, and the hash includes the errors.
- Data are re-reduced from raw NeXus. There is no converter for 2.x project files or calibrations.
- The peak-fitting calibration (`FitCalibration`) is deprecated. The ring-based calibration is the only calibration
  method, with a fixed recipe and no recipe JSON.
- Joint fits are not supported (unstable).

## Decisions (from the project owner, 2026-12-01)

| Decision | Detail |
|---|---|
| Release path | `next` (development) → `qa` (release candidate) → `main` (production) |
| 3.0 / 3.0.x / 3.1 | 3.0 on `main`; 3.0.x keeps the legacy code **deprecated**; 3.1 removes it, and starts on `next` only after 3.0.x is merged to `main` |
| Project file | NXstress replaces it entirely; data are re-reduced |
| Calibration hash | Includes the errors (#1141) |
| Peak-fit calibration | Removal waits for the recipe study; no recipe JSON; the recipe is fixed after the study |
| 2θ₀ (`TTH_0`) | To be removed from the calibration. Not scheduled; its design must come before the hash form and NeXus layout freeze |
| 2.x | Stays on `main` until 3.0 merges. A legacy deployment of 2.x is a deployment concern and out of scope here |
| Wavelength validity | Governed by the calibration hash once it runs; no deferred-defect entry for the 2.x `_check_wavelength` quirks |
| `next` is a fallback | `next` is also the quick-deploy option after a production failure, so it must stay deployable after every merge until the flip |

## Two tracks and the date they share

**Track 1: parallel reduction during the current cycle (to 19 Dec).** `next` reduces the same runs as production, side
by side, and the outputs are compared. This is the real-run regression of 3.0 against 2.x, started early. It needs only
the reduction slice of 3.0 in `next`, not the NXstress viewers.

**Track 2: the 3.0 release (before the next cycle).** Finish NXstress as the default, deprecate the legacy code, write the
migration guide, run the release-candidate regression, and promote `qa` → `main`.

Track 1 feeds Track 2: every difference found in parallel reduction is triaged before the release candidate.

## Milestones and schedule *(dates are proposals)*

| Milestone | Target | Content | Exit |
|---|---|---|---|
| **M0 Plan and tracking** | 4 Dec | Epic, issues, milestones, the "breaks 2.x" list started | Plan approved; issues filed |
| **M1 Parallel-reduction readiness** | 10 Dec | The reduction slice merged to `next` (see below); comparison tool; runbook | Production-equivalent reduction deployed from `next`; first comparison made |
| **M2 Parallel reduction running** | 10 to 19 Dec | `next` reduces live runs beside production; daily comparison; divergences triaged | Report: every difference explained or quantified |
| **M3 NXstress default** | 19 Dec (write), flip by about 9 Jan | NXstress completeness, reduction writes NXstress, viewers read it; flip PR | NXstress is the default on `next` |
| **M4 Calibration** | in parallel | Recipe study, ring-only window, deprecation of `FitCalibration`, NeXus-only calibration producers, 2θ₀ design | Fixed recipe approved; legacy calibration paths deprecated |
| **M5 Release** | release candidate in `qa` by about 12 Jan; `main` by about 30 Jan; cycle starts 2 Feb | Deprecation warnings, migration guide, docs, release-candidate regression, `qa` → `main`, tag, deploy | 3.0 on `main` |
| **M6 3.1** | after 3.0.x is on `main` | Remove the deprecated code, regenerate test data (#1148) | Legacy code gone |

The holiday gap (about 22 Dec to 2 Jan, *confirm*) leaves little review capacity. Nothing that changes a file format
should merge in that window.

## Parallel reduction: what has to be in `next`

The goal is that reduction in `next` is production-equivalent and can run unattended. The slice, in merge order:

1. **#1136** Reduction uses the run's monochromator calibration (`retrieve_calibration`). Not a draft; not reviewed.
2. **#1163 (#1141)** The applied calibration as a hashed record; nominal calibration. Currently a **draft**.
3. **#1140, #1142, #1143** Identity checks on combining, required `_errors`, DD-35.
4. **#1132 (#1099)** NXstress writes the calibration file's detector chain. **Has merge conflicts.**
5. **The missing-geometry defect** (recorded as "DD-34" in #1132, a number `next` already uses for another defect): a
   project file reduction writes to a new path has no instrument geometry, so NXstress cannot be written from it.
   Needed before reduction can write NXstress (issue P5).
6. **#1157** Backport of DD-35 to the 2.x line: closed as not planned (2026-12-02); #1143 is fixed on `next` only.

Without items 4 and 5, parallel reduction still works with the current project-file output, and that is enough to
compare reduced patterns with production. NXstress output in parallel is a stretch goal that depends on items 4 and 5
landing by about 10 December.

The parallel reduction runs on the development environment: a push to `next` already triggers the dev deployment
pipeline (`deploy-dev` in `test_and_deploy.yaml`). Pointing a parallel autoreduction at that environment is not in
this repository, and the person who runs it is still to be named (issue P1).

## Comparison method

- The same raw run, reduced by production (2.x) and by `next`, with the same calibration file. The comparison uses
  reduced diffraction patterns, the sub-run axis, the sample logs and the wavelength.
- Every difference is quantified (how large, in which runs, where on the pattern). The tolerance is **not** fixed in
  advance: it is set from the first comparison and approved with each difference, in line with the project rule that
  scientific changes are proposed with their effect.
- A difference that traces to production code is a proposal for approval, not a fix made in passing.
- The same tool becomes the release-candidate regression in M5.

## Constraints that apply to every issue

- Each production-code change needs your approval of that specific change, with its effect quantified.
- Targeted tests plus `pixi run mypy pyrs scripts tests` before pushing; CI runs the full suite.
- Code and test sub-agent reviews before any PR is opened; the findings go to you before they are acted on.
- PRs target `next`, except 2.x backports, which target `qa` and `main`.
- References in PRs use "Refs #N", never a closing keyword, for partial work.

## Risks

| Risk | Mitigation |
|---|---|
| Review capacity before 19 Dec and over the holidays | Keep the parallel-reduction slice small; merge in the order above; no format-breaking merges after about 19 Dec |
| 2θ₀ removal changes the hash and file layouts after they are frozen | Decide the 2θ₀ design (issue C5) before #1163/#1141 and the NeXus layout merge |
| 2.x vs `next` reduction equivalence was never verified (`DetectorModel` replaced part of reduction) | The comparison tool and parallel reduction are exactly this check |
| `next` stops being a fallback once the flip lands | The flip is one small PR, late; until then legacy paths stay |
| #1132 conflicts and open drafts slip | Resolve #1132 first; finish #1163 next |
| Parallel reduction is an operations task outside the repo | Name an owner and write the runbook (issue P1) |

## Open questions

1. Who runs the parallel reduction (issue P1).
2. Whether the release candidate in `qa` is enough by about 12 Jan, with production by about 30 Jan, as scheduled above.
3. When 3.0.x counts as stable enough for 3.1 to start.
4. The 2θ₀ removal: remove it from files and hash, or only stop refining it (decide before the hash form freezes).

## Confirmed by the project owner (2026-12-02)

- The next HFIR cycle starts 2 February 2027.
- The parallel reduction runs on the development environment.
- The flip PR stays out of the holiday window.
- The fixed recipe ships in 3.0 as the default, with recipe save and load deprecated; removal waits until 3.1.
