# RED, GREEN And Refactor Evidence

RED1: new math tests failed collection with
ModuleNotFoundError: semantic_retraining.hybrid_improvements_math.
GREEN1: seven initial tests passed in3.51seconds.

RED2: adapter parity failed because the readout module did not exist; a
three-premise test failed the initial one/two-support-only pooling check.
GREEN2: eleven tests passed in3.33seconds after extending evaluation-only handling.

Real-checkpoint smoke exposed an incorrect use of item_fidelity: QueryAdapter
has no input_to_independent attribute. This was corrected to use the original
scorer directly on the experimental mechanism, with a regression test. Original
scientific code was NOT patched. The complete A0/seed0 application smoke passed.

Synthetic RED: the initial positive product example unexpectedly shared products
as well as means. Replaced the positive control with an explicit-membership
example that products can separate, and retained the failed construction as an
important noninjectivity counterexample rather than claiming general recovery.
GREEN:14tests passed in3.55seconds.

Report/publication RED: missing report module and missing publication module.
GREEN:16tests passed in19.08seconds, including eight PNG/PDFfigures and refusal
to invoke Git before scientific completion. Added idempotent reports, tamper
detection and paired episode resampling tests;18passed in4.58seconds.

The combined legacy/new preflight passed94tests in20.31seconds before the final
additional regression tests. The current authoritative result, exact interpreter,
test paths and stdout are artifacts/hybrid_improvements_20261210_v1/preflight.json.
Additional fixed-smoothing parity and reporting-resume tests run in that gate.

The final expanded preflight passed99tests in8.20seconds. This includes initial-
swappability characterization and mask-only padding pair/weight invariants. A
missing-entropy RED exposed silent entropy-to-index conversion; the corrected
adaptive rule preserves NaN instead. Frozen original artifacts were not modified.

Production-launch preflight:100passed,2upstream pandas warnings,10.16seconds.
The additional entry-point regression checks the documented command without
PYTHONPATH from an unrelated working directory. The initial CLI smoke exposed a
missing project-root import; it now follows the existing repository entry pattern.
Frozen code_registry.json contains19source/test/entry/dependency/notes hashes.

December11engineering repair: analytic missingness regressions first failed
collection; four additional original-scorer empty-group regressions then failed
with an AxisError. Combined GREEN:108passed in13.27seconds. The first real analytic
grid cell passed all four mechanisms with6930item rows each and unchanged original
scoring on defined cases. Undefined cases remain NaN, never fabricated negatives.
The initial19source snapshots and completed-output hashes remain preserved;
active_code_revision.json points to the separately audited repair registry.

Refactor: vectorized ridge preserves the older nested decoder within1e-5;
information-matched adapters share inputs; exact deterministic predictions are
not pseudo-replicated across network seeds; original losses/samplers remain reused.

Final December 11 regression sequence: RED exposed missing bounded table loading,
unpreserved lifetime memory history and unnecessary full-table loading when no
conditional results exist; a further regression required bounded CSV chunks.
GREEN: 113 tests passed. The 7,823,970-row production table retained the same rows,
values and ordering with approximately 1.70 GB peak RSS in the standalone reader.
Paired statistics and direct contrasts match the original implementations.

The final novel-record regression was RED on a missing identifier-preserving
helper. GREEN: 115 tests passed in 9.42 seconds (two unchanged upstream pandas
warnings). Existing IDs are preserved and mismatches rejected without mutating
stimuli or predictions. All completed outputs, source-history snapshots and
partially written novel predictions are hash-preserved by the successor registry.
The resumed run passed scientific completion and produced all ten reports and
eight nonblank PNG/PDF figures with source CSVs. Publication verifies those
hashes again independently. No extra scientific experiments were launched.

Reproduce:

```bash
.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-hybrid-improvements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage preflight
```
