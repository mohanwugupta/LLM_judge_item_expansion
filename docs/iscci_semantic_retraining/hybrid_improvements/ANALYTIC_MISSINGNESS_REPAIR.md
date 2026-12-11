# Analytic Missingness Engineering Repair

Date: December 11, 2026. Revision: analytic_missingness_v1.

The first run stopped at raw_reliability_grid after all32context-application
evaluations completed. No new full ISC40/CI400fits had completed. The generic
predict_task helper intentionally rejects missing neural predictions; passing an
exact analytic mechanism through it incorrectly rejected structurally undefined
supports. The original specification already requires those cases to remain
missing, with coverage reported separately.

The repair is restricted to analytic mechanisms without a learned context network:
reuse the established analytic_items scorer, retain every original trial, and
record defined/zero_likelihood/unsupported_support_size (or other exact status).
Never turn a missing association into a negative prediction. Unexpected nonfinite
predictions for mathematically defined supports still fail. The original strict
neural prediction guard is unchanged, as are all finite scores and all scientific
settings, matrices, samplers, architecture, weights, and thresholds.

The full-stimulus smoke also exposed empty premise groups passed by the original
scorer. The analytic adapter now retains an empty two-dimensional posterior with
the correct feature axis. All four integration rules return correctly shaped
empty outputs. No nonempty calculation changes.

TDD RED: new analytic_task_predictions import failed; the subsequent empty-group
regressions failed with an AxisError. GREEN: regression tests cover missingness,
finite-score parity, original neural-guard preservation, unexpected numerical
errors, all four empty-group paths, and active-revision tamper detection. The exact
current combined suite result is retained in preflight.json. A real-stimulus smoke
exercises all four mechanisms in the first reliability-grid cell before resume.

The original code_registry.json is NOT replaced. All19original source files were
hash-verified and snapshotted before edits, along with the failure log, status,
original preflight, and1,344hashes covering the completed32evaluations. A separate
versioned code registry identifies the five corrected implementation files and
new regression tests, references the original registry hash and source snapshots,
and checks unchanged completed outputs. An explicit active_code_revision.json
pointer selects the reviewed repair. Unlisted source changes still fail.

All artifacts are under
artifacts/hybrid_improvements_20261210_v1/engineering_revisions/analytic_missingness_v1/.
This is an implementation repair, not a new scientific condition or a reset of
the resource budget. Completed work is reused. Publication remains blocked until
the full scientific study passes its completion gate.

Resume and inspect:

```bash
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage launch
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage status
```
