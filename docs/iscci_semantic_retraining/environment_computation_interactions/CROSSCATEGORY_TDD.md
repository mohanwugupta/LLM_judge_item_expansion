# Workstream D RED/GREEN Evidence

## RED 1: Tests Before Implementation

Command (2026-12-11):

```sh
ISC-CI_LLM_validation/.venv/bin/python -m pytest -q ISC-CI_LLM_validation/tests/test_environment_interactions_crosscategory.py
```

Exit code 2, expected collection failure, before the implementation file existed:

```text
ERROR collecting test_environment_interactions_crosscategory.py
ImportError: cannot import name 'environment_interactions_crosscategory' from 'semantic_retraining'
1 error in 0.66s
```

Tests specify fixed policy, prevalence-adjusted bridges, independent reproducible
draws, exact removal margins, within/concentration controls, source/K10 scientific
stops, validity gates, bounded diagnostics, Experience parity/undefined supports,
task strata, balanced paired inference/undefined statistics, primary-only jobs,
native resume/frozen encoder/lock/budget, and no-valid-draw stopping.

Before implementation, the hand-calculated bridge fixture expectation was corrected
from .375 to .625: the pure feature contributes 0, the 2+2 feature contributes
(8/12)/(16/30)=1.25, and the mean is .625. No scientific gate was weakened.

## Environment Check

The validation subdirectory venv imports torch but lacks `jsonschema`, required
by the existing stage1_collection utility. Its first implementation test attempt
stopped at `ModuleNotFoundError: No module named 'jsonschema'` (exit 2, 0.68s).
The repository `.venv/bin/python` already has the required dependencies. All
subsequent tests used that environment; no dependencies or historical files were
modified to work around the missing package.

## Incremental RED/GREEN

All commands used `.venv/bin/python -m pytest -q` and the owned test module.
New assertions were executed before their corresponding implementation changes.

| Revision | Observed Output | Interpretation |
| --- | --- | --- |
| Constructor/gates/jobs/native resume | 1 failed, 14 passed in 2.24s | Missing offline/run entry points |
| Added preparation/default-run/drift/summary tests | 4 failed, 15 passed in 3.08s | Missing offline, exact_context_item, bootstrap_summary |
| Implemented offline/scoring/analysis/run | 19 passed in 2.82s | GREEN |
| Added reporting/cost/primary-only fitting tests | 3 failed, 19 passed in 3.35s | Missing public schema/cost helper and explicit job scope guard |
| Implemented schemas/cost/guard | 22 passed in 3.30s | GREEN |
| Added missingness/analytic trial retention tests | 2 failed, 22 passed in 3.10s | Missing maximum coverage fields; context trials collapsed to one item row |
| Added RESULTS fragment test in isolation | 1 failed, 24 deselected in 1.18s | Missing write_results |
| Added coverage fields, original context trial merge, numerical report fragment | 25 passed in 2.86s | GREEN |

The context-trial regression retains all participant rows and their order while
mapping c1/c2 predictions by Participant Group. Undefined drift supports stop
before invoking LCA. The statistical tests reproduce entirely undefined and
partially undefined bootstrap outputs and require explicit finite denominators.

## Final Regression

Command:

```sh
.venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_environment_interactions_crosscategory.py \
  ISC-CI_LLM_validation/tests/test_environment_interactions_study.py \
  ISC-CI_LLM_validation/tests/test_causal_interventions.py \
  ISC-CI_LLM_validation/tests/test_causal_evaluation.py \
  ISC-CI_LLM_validation/tests/test_capacity_exposure.py \
  ISC-CI_LLM_validation/tests/test_experience_math.py \
  ISC-CI_LLM_validation/tests/test_hybrid_improvements_analytic_behavior.py \
  ISC-CI_LLM_validation/tests/test_hybrid_improvements_bounded_statistics.py \
  ISC-CI_LLM_validation/tests/test_foundations_completion.py
```

```text
........................................................................ [ 94%]
....                                                                     [100%]
76 passed in 6.04s
```

An earlier relevant-regression-only run passed 48 tests in 5.00s. An initial
regression command referenced nonexistent test_hybrid_improvements_application.py
and test_hybrid_improvements_analysis.py, exiting 4 with no tests run. The
discovered existing analytic_behavior/bounded_statistics suites were used in
the successful command above. No tests were weakened to hide these failures.

## Read-Only Real-Source Audit

After the gates were frozen and synthetic tests passed, a 15.62-second audit
called _source_environments(), construct_draw() and validate_draw() for all
three fixed seeds in V6 and NOVA. A precondition required the historical
characterization registry already to exist. No study artifacts, historical
files, behavioral predictions or checkpoints were written by this audit.

Numerical outputs are preserved in CROSSCATEGORY_SPECIFICATION.md. All six
primary pairs failed: V6 lost 2,956 assignments against target 3,636; NOVA lost
15,248 against target 15,248 but bridge drop/separation were below frozen gates.
The audit reported `valid_primary_pairs: 0`, `new_native_fits: 0`.
Thresholds were not relaxed after observing these environmental results.

## Final Source Hashes

SHA-256, after all implementation/specification changes and the final passing
regression command (the evidence file itself is excluded to avoid self-reference):

```text
6742b5848da9f9b20b6d45af621c20b6c9dc8e66f87b30990a8439ebda99b681  ISC-CI_LLM_validation/semantic_retraining/environment_interactions_crosscategory.py
98719fafa8659002d1ed60b99f4ce295df3f964aad65b4ad5cd3cee6d9dd7f2d  ISC-CI_LLM_validation/tests/test_environment_interactions_crosscategory.py
10e84a41e996747ad2dcee7da04a9f65bbd9d3ab1ad9ad1745beb90e25570e86  docs/iscci_semantic_retraining/environment_computation_interactions/CROSSCATEGORY_SPECIFICATION.md
```

## Requested Real Preparation Smoke Test

After the final GREEN regression, the user explicitly requested real prepare()
before the parent's global manifest/source freeze. Ran with
OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1:

```python
r = prepare()
j = jobs()  # Calls prepare again: verifies completion/source hashes on resume.
```

Actual result, in 31.9917435 seconds:

```json
{
  "status": "prepared",
  "valid_primary_draws": {"v6": [], "nova": []},
  "primary_replication_complete": false,
  "new_native_fits": 0,
  "environment_rows": 38
}
```

OUTPUT/D/preparation/manifest.json and complete.json now freeze 38 matrices,
the policy/specification/source hashes, validity audits, costs and scientific
stops for all six primary pairs. REPORT/D/validity.csv includes numeric bridge,
displacement, Hamming and control-matching fields for parent Figure 7;
REPORT/D/matrix_diagnostics.json preserves complete margin/structure diagnostics.
The separately named relaxed V6 draws are retained but schedule no primary fits.

No long training, paid calls, threshold changes, stage extensions, or historical
artifact edits were performed. Only requested new D artifacts/reports were
generated. Full run() exact/task analyses and RESULTS.md generation remain
parent-invoked after the global source/code freeze. The code, tests and frozen
specification hashes above are unchanged by this preparation smoke test.
