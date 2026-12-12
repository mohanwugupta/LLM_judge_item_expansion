# Workstream B TDD Evidence

## RED, 2026-12-11

Tests were written before `environment_interactions_heldout.py` existed.

Command: `.venv/bin/python -m pytest tests/test_environment_interactions_heldout.py -q`

```text
==================================== ERRORS ====================================
_______ ERROR collecting tests/test_environment_interactions_heldout.py ________
ImportError while importing test module
tests/test_environment_interactions_heldout.py:12: in <module>
    from semantic_retraining import environment_interactions_heldout as b
E   ImportError: cannot import name 'environment_interactions_heldout' from 'semantic_retraining'
=========================== short test summary info ============================
ERROR tests/test_environment_interactions_heldout.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 error in 0.45s
```

Exit status: 2, expected missing implementation. No neural training launched.

## Coverage

Tests exercise semantic/auxiliary exact, near and complementary-column leakage;
positive object-task reconstruction; common nested object-disjoint splits;
train-only decoder preprocessing; outer-label perturbation; constant labels;
linear/logistic/nonlinear decoding; prevalence-normalized and balanced scores;
calibration bin coverage; native and information-matched compression; exact
context application; checkpoint inventory; resource estimates; immutable
preparation; external training, common lock, budget checks and resumption.

The tests were subsequently moved, at the parent's explicit request, to
`ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py` so combined
preflight discovers them. The initial RED command above is retained verbatim.

## Implementation RED

The first implementation exposed the native dataset's immutable array when
masking auxiliaries. The scientifically valid tests were not weakened:

```text
.FF.......F..F.F                                                         [100%]
E   ValueError: assignment destination is read-only
5 failed, 11 passed in 2.56s
```

Fix: construct the editable audit frame from `original.values.copy()`, preserving
the immutable original dataset. This also applies when the auxiliary mask is empty.

Before implementing execution helpers, added actual diagnostic integration and
native-prefix tests, then executed them:

```text
................FFF                                                      [100%]
FAILED test_complete_execution_contract_is_implemented
E   AssertionError: frozen_diagnostics
FAILED test_diagnostic_bundle_resumes_and_writes_figure_contracts
E   AttributeError: module has no attribute '_diagnostic_bundle'
FAILED test_native_profile_is_locked_and_prefix_retained
E   AttributeError: module has no attribute '_training_cost_gate'
3 failed, 16 passed in 2.38s
```

All referenced execution helpers were then implemented, not stubbed. Additional
end-to-end regression exercises frozen decoding, existing-snapshot trajectories,
the native fit dispatch (mock trainer only), heldout decoding, collation and all
completion markers. Actual decoder fits and file persistence execute in that test;
only native training and the separately-tested cost gate are mocked.

## GREEN

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py -q
.....................                                                    [100%]
21 passed in 8.94s
```

Focused existing infrastructure regression (before the last two additional B
tests):

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py ISC-CI_LLM_validation/tests/test_foundations_math.py ISC-CI_LLM_validation/tests/test_foundations_probes.py ISC-CI_LLM_validation/tests/test_foundations_training.py ISC-CI_LLM_validation/tests/test_nova_training.py ISC-CI_LLM_validation/tests/test_hybrid_improvements_math.py -q
.......................................                                  [100%]
39 passed in 6.47s
```

## Real Input and Checkpoint Smoke

Executed `prepare()` on the real human350/V6 inputs: 64 new ISC40 fits and 144
total job entries. No native fits were started. Final target widths and positive
pair counts determine memory/storage estimates in `REPORT/B/cost_estimates.csv`.

Executed the real `B_human_unified_frozen_diagnostics_seed0` job using
`run(allow_training=False, ident=...)`. It completed with a verified per-job marker,
all three decoder families, prevalence baseline, known/OOF modes, exact versus
recovered query membership, historical native query controls and numerical
`REPORT/B/RESULTS.md`. Its mean OOF Brier values on eight prespecified properties:

| Representation | Linear | Logistic | Nonlinear |
|---|---:|---:|---:|
| ISC64 | .053178 | .040736 | .030914 |
| PCA64 | .019586 | .020284 | .021694 |
| SVD64 | .019411 | .020324 | .021477 |

These are one-seed, previously trained property diagnostics, not heldout-property
or population-inference results. The decoder raw predictions, fit/iteration/warning
records and calibration/query source tables are retained in the B output folder.
No historical artifact/source/config was changed. No native epoch1 profile or
ISC40 fit was run. Parent owns immutable source hash verification and global gates.

## Trajectory Scope Regression

Real inventory audit found human snapshots 30/40/50/60/70 and V6 snapshots
5/10/20/30/40. Added epoch70 to the synthetic inventory before bounding selection:

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py -q -k geometry_diagnostics
E   assert [5, 20, 40, 70] == [5, 20, 40]
1 failed, 20 deselected in 2.55s
```

Fix restricts existing trajectory snapshots to epochs 1--40. Missing early human
snapshots are explicit inventory limitations, not a reason to launch new training.

Final B-only GREEN after that fix:

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py -q
.....................                                                    [100%]
21 passed in 8.38s
```

Broad concurrent regression snapshot:

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_*.py ISC-CI_LLM_validation/tests/test_foundations_*.py ISC-CI_LLM_validation/tests/test_nova_training.py ISC-CI_LLM_validation/tests/test_hybrid_improvements_*.py -q
2 failed, 195 passed, 2 warnings, 3 errors in 44.81s
```

All five nonpassing cases belong to the concurrently implemented reporting module:
three fixture errors for absent `_final_statistics`, one absent
`accessibility_query_pairs`, and one absent `_final_statistics` test. They are
outside B ownership and were reported to the parent, not edited here. This is a
snapshot during independent concurrent work, not a final global preflight claim.
The two warnings are from unchanged upstream pandas assignment code. `git diff
--check` was clean. Parent must rerun combined preflight before freezing/launching.

## Bounded Stratification Followup

Added tests before either summary helper existed. They check fixed metadata-only
bin assignment under score perturbation, exact bin boundaries, undefined skill,
unknown human taxonomy, distinct feature/seed/draw counts, diagnostics draw=-1,
empty schemas, warning text/iteration retention and unverified MLP convergence.
Extended the existing full-run test to require both new collated CSVs.

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py -q -k 'stratified_reconstruction or decoder_convergence'
FFF                                                                      [100%]
E   AttributeError: module has no attribute 'stratified_reconstruction'
E   AttributeError: module has no attribute 'stratified_reconstruction'
E   AttributeError: module has no attribute 'decoder_convergence'
3 failed, 21 deselected in 2.77s
```

GREEN after implementing helpers and integrating collation:

```text
$ .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_heldout.py -q
........................                                                 [100%]
24 passed in 10.43s
```

This followup fits no new experimental models. It summarizes existing completed
reconstruction CSVs and decoder fit JSONs into `stratified_reconstruction.csv` and
`decoder_convergence.csv`, retaining fixed-budget MLP interpretation qualifiers.
