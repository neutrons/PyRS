# Draft issues for the PyRS 3.0 transition

Companion to [plan.md](plan.md). **Filed on 2026-12-02** under the epic #1176; the keys map to issue numbers as listed
below, and the issues on GitHub are the source of truth from now on (this file is the original draft). Each `## ISSUE <key>` block is one issue: the line after
the title gives the milestone, then a body. Keys (P1, S2, ...) stand in for issue numbers in "Depends on" until the
issues are filed, then they are replaced by the real numbers. **Milestones:** `PyRS 3.0` exists; `PyRS 3.1` has to
be created. **Existing issues** are linked, not duplicated: #1054, #1099, #1140 to #1143, #1146, #1147, #1148, #1157,
#1164, #1172.

Every issue that changes scientific production code ends with the same condition: **each change is proposed with its
effect quantified and needs approval; no value changes unless stated.**


**Key to issue number:** P1 = #1177, P2 = #1178, P3 = #1179, P4 = #1180, P5 = #1181, P6 = #1182, S1 = #1183, S2 = #1184, S3 = #1185, S4 = #1186, S5 = #1187, S6 = #1188, S7 = #1189, S8 = #1190, S9 = #1191, S10 = #1192, C1 = #1193, C2 = #1194, C3 = #1195, C4 = #1196, C5 = #1197, C6 = #1198, D1 = #1199, D2 = #1200, D3 = #1201, D4 = #1202, R1 = #1203, R2 = #1204, R3 = #1205, K1 = #1206, K2 = #1207, K3 = #1208, K4 = #1209, K5 = #1210.

---

## EPIC: PyRS 3.0: NXstress and NeXus calibration replace project files and JSON calibration
Milestone: PyRS 3.0

The body is [plan.md](plan.md): goal, decisions, the two tracks (parallel reduction to 19 Dec, the 3.0 release before
the next cycle), milestones, risks and open questions. Child issues are listed as a checklist, grouped by milestone.

Checklist: P1-P6 (parallel reduction), S1-S10 (NXstress replaces the project file), C1-C6 (calibration), D1-D4 and
R1-R3 (deprecation, docs, release), K1-K5 (3.1 removals, separate milestone), plus the existing #1054, #1099,
#1140-#1143, #1146, #1147, #1148.

---

## ISSUE P1: Parallel reduction in the current cycle: owner, scope and runbook
Milestone: PyRS 3.0

**Goal.** `next` reduces live HB2B runs beside production until the cycle ends on 19 Dec, and the outputs are compared.

**Scope.** Name who runs it; which runs (all, or a defined sample); which environment (a push to `next` already triggers
the dev deployment, `deploy-dev` in `test_and_deploy.yaml`); where the outputs go; how a failure is reported. Write a
short runbook in `docs/planning/v3_transition/`. Nothing in the production autoreduction changes.

**Depends on.** P4 (the slice merged). **Done when.** Parallel reduction runs unattended on at least one run, and the
runbook says how to start and stop it.

## ISSUE P2: Reduction comparison tool: production (2.x) against `next`
Milestone: PyRS 3.0

**Goal.** One re-runnable script that takes a raw run and a calibration, reduces it with 2.x and with `next`, and
reports the difference: reduced patterns, the sub-run axis, sample logs and wavelength.

**Scope.** Committed in `tests/scripts/` or `tools/` (the #1097 study scripts were never committed). Reads `/HFIR`, so
it is not a normal test. It writes a table (CSV) and the largest differences with where they occur. No tolerance is
built in: it is set from the first comparison.

**Depends on.** none. **Done when.** It runs on two real runs and the table is attached to P3. It is reused by R1.

## ISSUE P3: Parallel reduction: triage and report
Milestone: PyRS 3.0

A running log. Each difference found by P2 gets an entry: the run, the size, and a cause (geometry, calibration
reading, binning, a logged value, other). A cause in production code is a proposal for approval (not fixed in
passing). At the end of the cycle: a short report in `docs/ground_truths.md`. **Depends on** P1, P2.

## ISSUE P4: Land the parallel-reduction slice in `next`
Milestone: PyRS 3.0

A tracking issue for the merge order, with the existing PRs linked: #1136 (per-monochromator calibration in
reduction), #1163 (calibration hash record and nominal calibration, draft), #1140/#1142/#1143, #1132 (NXstress chain,
has conflicts), then P5. Check file overlap before each merge. `next` must stay deployable after each. **Done when** all
are merged or consciously deferred, with the reason.

## ISSUE P5: A project file written by reduction has no instrument geometry
Milestone: PyRS 3.0

A project file that reduction writes to a new path has no instrument geometry, so NXstress cannot be written from it.
It affects Manual Reduction's output and blocks S3. #1132 records it as "DD-34", but `next` already uses DD-34 for
`calculate_sub_run_time_average` returning NaN, so the entry needs a new number when #1132 is rebased.
**Scope:** write the geometry. **Tests:** reduce, write, read the geometry; write NXstress from the result.
**Approval:** production code. **Depends on** none.

## ISSUE P6: Parallel reduction: NXstress output (stretch)
Milestone: PyRS 3.0

If #1132 and P5 land by about 10 Dec, the parallel reduction also writes NXstress, so the NXstress path is exercised
on real runs. Otherwise it waits for S3. **Depends on** #1132, P5.

---

## ISSUE S1: Gap analysis: what the project file stores and where NXstress holds it
Milestone: PyRS 3.0

A table of everything `HidraProjectFile` reads and writes: raw counts per sub-run, reduced diffractograms per mask
with variance, masks (detector and solid angle), sample logs and units, instrument geometry, efficiency correction,
reduction provenance, peaks, wavelength, sub-run labels (DD-17). For each: where NXstress holds it today, or what has
to be added, or an explicit decision to drop it. Output: `docs/planning/v3_transition/gap_analysis.md`. **Depends on**
none. **Done when** every row has a decision, and S2 lists the additions. No code.

## ISSUE S2: NXstress holds every field the project file did
Milestone: PyRS 3.0

Implements the additions from S1 in NXstress write, append and read. Schema changes follow the vendored definitions
(#1127). No old layout is read. **Depends on** S1, #1140, #1142. **Approval:** production I/O, per addition.
**Tests:** a round trip for every field against the real fixtures.

## ISSUE S3: Reduction writes NXstress
Milestone: PyRS 3.0

Manual Reduction and the scripts (and the autoreduction entry point) write NXstress by default when the flag is on.
The workspace carries its applied calibration record (#1141), so NXstress records it. **Depends on** S2, P5, #1132.

## ISSUE S4: Peak fitting reads and writes NXstress only
Milestone: PyRS 3.0

`PeakFittingModel` and the viewer load NXstress, fit, and save NXstress. Includes #1147 (why autoreduced data could not
be loaded into the stress/strain visualization). The `.h5` loader stays, deprecated (D1). **Depends on** S2, S3.

## ISSUE S5: Texture fitting reads and writes NXstress
Milestone: PyRS 3.0

As S4 for `TextureFittingModel` and the viewer. Includes the open save crashes in #1080 if they touch this path.
**Depends on** S2, S3.

## ISSUE S6: Combine runs reads and writes NXstress
Milestone: PyRS 3.0

`CombineRunsModel` merges NXstress inputs and refuses different calibration hashes (#1146). **Depends on** S2, #1146.

## ISSUE S7: Strain/stress viewer on NXstress
Milestone: PyRS 3.0

Loads and saves NXstress for all directions (phase 3, #1123). Includes #1164 (NaN sample positions abort the viewer).
**Depends on** #1123, S2.

## ISSUE S8: Detector calibration window loads reduced data from NXstress
Milestone: PyRS 3.0

**Dropped 2026-12-02 (#1190 closed as not planned): the calibration window loads raw data only.**

The window's data loading uses NXstress; the calibration it computes is exported as `.nxs` (C4). **Depends on** S2.

## ISSUE S9: Scripts and command-line tools on NXstress
Milestone: PyRS 3.0

`pyrsplot`, `create-mask`, and any script that reads or writes a project file. The `pyrs-calibration` CLI is
deprecated, not changed (C3). **Depends on** S2, S3.

## ISSUE S10: The flip: NXstress and `.nxs` calibration become the defaults
Milestone: PyRS 3.0

One small PR. After it `next` is no longer a drop-in 2.x fallback by default, so it comes last in M3 and **not** in the
holiday window. Flag semantics: new formats on by default, legacy paths remain and are deprecated (D1). **Depends on**
S3-S9, C4. **Approval:** per change. **Done when** the full suite passes and the migration guide (D3) is merged.

---

## ISSUE C1: Recipe study: which recipe for the ring calibration
Milestone: PyRS 3.0

**Goal.** Decide the ring calibration's fixed recipe (the staged passes, polish, stage order) from data. #1097 settled
strips, rounds, mask, start point and the 2θ₀ hold, but never varied the recipe.

**Scope.** Variants: 1, 2, 3 (and more) staged passes; polish on and off; staged versus a single joint stage. Data: all
calibration runs in the current calibration folder (IPTS-36131), both monochromators. Measures: converged status, the
held-out residual (the #1074 method), parameter precision, parameters at a bound, run time. Rule: the cheapest recipe
within precision of the most thorough one on every run, converging on the hard runs (the slit runs and HB2B_3489). No
comparison with deployed calibrations. The script is committed and takes the folder or a run list, so it can be re-run
when the folder changes (every few years). **Output:** a `docs/ground_truths.md` section and a recipe **proposal for
approval**. **Gates** C2 and K3. Refs #1097, #1090, #1074.

## ISSUE C2: The fixed recipe is the default; recipe save and load are deprecated
Milestone: PyRS 3.0

After C1 and your approval of the recipe: the calibration window runs the fixed recipe, and saving or loading a recipe
JSON warns that it will be removed in 3.1 (removal is K3). **Depends on** C1. **Approval:** the recipe values are
production choices; no invented parameters.

## ISSUE C3: The peak-fitting calibration is deprecated
Milestone: PyRS 3.0

`FitCalibration` and the `pyrs-calibration` CLI print a deprecation message where used, and the calibration window no
longer offers the peak-fit method by default. Production already uses the ring method. Removal is K3 and waits for
C1. **Depends on** none (the removal depends on C1).

## ISSUE C4: Calibration is written as `.nxs`; JSON is deprecated
Milestone: PyRS 3.0

The window's Export, the ring driver and the scripts write `.nxs` calibrations (with diagnostics, the hash and the
errors). Writing or loading a JSON calibration warns. Load Calibration offers `.nxs` first. **Depends on** #1141
(hash), #1142, C5 (the 2θ₀ design).

## ISSUE C5: Remove 2θ₀ (`TTH_0`) from the calibration: design and proposal
Milestone: PyRS 3.0

**Decision needed before the hash form and the NeXus layout freeze.** Removing `TTH_0` changes the number of values in
the hash (#1141/#1163), the transformation chain (#1099/#1132), the JSON and NeXus layouts, and the multi-monochromator
offsets (#1090). This issue is a short design: what to remove from the recipe, the files, the hash and the chain; how
2.x files that carry `TTH_0` are handled while deprecated; the effect on pixel 2θ for the held-at-0 single run
(none, by #1097). **Output:** a proposal for approval. The implementation is a separate issue once approved.

## ISSUE C6: Nominal calibration in reduction
Milestone: PyRS 3.0

`nominal_calibration(mono)` is used when no calibration file is given (part of #1141). A tracking issue so the
reduction, NXstress and project-file writers all stop using `None` for "nominal". **Depends on** #1141.

---

## ISSUE D1: Deprecation warnings on every legacy path, with tests
Milestone: PyRS 3.0

Each legacy path says what replaces it and in which release it goes: the JSON calibration reader and writer, the
project-file reader and writer, the `.h5` file types, `FitCalibration`, the CLI, recipe JSON. Console message from
scripts, a visible note in the GUI. Messages go to the terminal only; no log files. A test asserts each warning.
**Depends on** C2, C3, C4, S10.

## ISSUE D2: Compatibility contract and "breaks 2.x" list
Milestone: PyRS 3.0

A running document (`docs/planning/v3_transition/breaks_2x.md`), started now from what `next` already changes: strict
`Lambda` (#1098), incomplete-calibration refusal, mixed-calibration refusal (#1140), saves refusing data without a
calibration (#1163), new NXstress and `.nxs` layouts, the reworked reduction path. Every PR that touches a legacy path
adds a line. Becomes the core of D3.

## ISSUE D3: Migration guide
Milestone: PyRS 3.0

What changes for a user: re-reduce from raw NeXus (no converter); `.nxs` calibrations; what is refused and why; how
to tell which version made a file; where 2.x remains available (deployment, outside this repo). From D2.

## ISSUE D4: User and developer documentation for 3.0
Milestone: PyRS 3.0

`docs/user/source/basics/basics.rst`, `math/uncertainty.rst`, the API pages, `docs/developer/`, and
`.github/copilot-instructions.md` where it mentions `FitCalibration` or project files. The calibration chapter
describes the ring calibration only.

## ISSUE R1: Release-candidate regression: 3.0 against 2.x on real runs
Milestone: PyRS 3.0

Run P2 on a defined set of real runs (both monochromators, several sample types) on the release candidate, and record
the result in `docs/ground_truths.md`. Gate for R2. Any difference is quantified and approved, not silently accepted.

## ISSUE R2: Release: `next` → `qa` → `main`, tag and deployment checklist
Milestone: PyRS 3.0

`next` to `qa` as a release candidate; R1 passes; `qa` to `main`; tag 3.0; the deployment checklist (autoreduction
cutover is an operations step, outside this repo). 3.1 development on `next` waits until 3.0.x is merged to `main`.

## ISSUE R3: Packaging and CI check for 3.0
Milestone: PyRS 3.0

The conda package builds from `main`; the published label is right; the 2.x package stays installable (the
`next` cleanup step keeps five builds under its label: confirm the release builds are not under it).

---

## ISSUE K1: 3.1: remove the JSON calibration reader and writer
Milestone: PyRS 3.1

`calibration_file_io.py`'s JSON paths, `calibration_from_dict`, the JSON recipe paths. After 3.0.x is merged to `main`.

## ISSUE K2: 3.1: remove `HidraProjectFile`, the `.h5` file types and the `nxstress.enable` flag
Milestone: PyRS 3.1

Includes DD-16 (the hard-coded `.h5` extension in about ten GUI filters).

## ISSUE K3: 3.1: remove `FitCalibration`, the `pyrs-calibration` CLI and recipe JSON
Milestone: PyRS 3.1

Needs C1 done and the fixed recipe approved. Tidy the comments that say "mirrors FitCalibration" in `pixel_refinement`
and `pixel_pos_calibration`; a repo-wide search for `FitCalibration` returns nothing at the end. Closes DD-28, DD-30
and #416 if they are still open.

## ISSUE K4: 3.1: regenerate test data and rewrite the project-file tests
Milestone: PyRS 3.1

#1148 plus about 58 test files and the `tests/data` fixtures: re-reduce to `.nxs`, and drop the tests of removed
code.

## ISSUE K5: 3.1: implement the 2θ₀ removal (if approved in C5)
Milestone: PyRS 3.1 (or 3.0 if C5 lands before the formats freeze)

The implementation of the approved C5 design.
