# C6 Conditional Cross TDD

Only the new sampling-cross module, its test module and these two documents are
owned. Generated evidence belongs to OUTPUT/C_sampling_cross/validation.

RED: tests were written before the module; the initial run failed collection
because environment_interactions_sampling_cross did not exist. Subsequent RED
cycles exercise immutable episode-bank resumption and completion-after-status.
Retain initial RED, intermediate and final GREEN logs without overwriting them.

Tests cover nonhuman gate magnitude, entropy, interval and four-seed requirements;
wrong distribution, undefined evidence and duplicate gate rows; exact twelve-job
scope and locked prior; ordered identities; shared four-cell draw/seed/item
pairing; incomplete cells; no-training default; not-triggered exclusion of human
scoring; common training gates; measured retained journal-verified prefix;
create-once episode bank; completion ordering; and finally-accounted CPU.

Run from repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=ISC-CI_LLM_validation:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_sampling_cross.py -q
```

Production preparation is cheap and outcome-blind. No actual two-epoch prefix,
long training, human scoring, gate decision, parent-file changes or historical
artifact changes are authorized in this implementation session. Tests use tiny
synthetic arrays and mocked fit/profile execution. Final counts, timings and
source hashes are recorded in validation evidence after execution.

## Final Validation

Final cross GREEN:25 tests passed, including a complete synthetic32-cell
analysis/cache roundtrip with partial shared coverage. RED evidence also
reproduced lost final completion, bank regeneration and completed-cache gate
bypass; all are fixed. Numeric-looking item IDs are read as strings from new
scoring caches so original metadata joins remain stable.

Real prepare() froze12 candidates and32 reference-cell records before actual A5
training, validating all16 uniform checkpoints and their frozen embeddings.
Reserved incremental storage is640,195,104 bytes. The first driver's diagnostic
print failed after successful preparation; its finally block charged current
process CPU. Its log is preserved rather than relabeled as a successful timing
measurement. A subsequent verified-prepare resume measured0.0478033341 seconds
elapsed and0.034018 process-CPU seconds, retained with phase explicitly labeled
verified_prepare_resume. This is not a measurement of initial preparation cost.

No gate decision or production prefix/full fit was run. Shared counters were
not reset, and neither historical sources nor A/C manifests were refreshed.
The parent must rerun source-bound preflight after receiving the stable final
source hashes; a previously rejected mid-edit validation is not a passing gate.

## Final Checkpoint Encoding Repair

Parent integration identified a genuine representation-of-bytes distinction:
A.fit saves its default-CSV int64 matrix hash; C's historical uniform validator
hashes int8 bytes. A new RED test saves a real native-format checkpoint and
demonstrates that equal binary values have different hashes under these encodings
and that the old C validator rejects the valid int64 checkpoint. Eleven new RED
tests failed before the local validator existed; all36 cross tests now pass.

Only the new cross module handles this distinction. actual_A5 and B1_A5 cells
require the original int64 binary CSV encoding, exact saved matrix-byte hash,
ordered object/task IDs, condition, paired seed, epoch400, native SETTINGS,
locked-prior provenance and exact frozen embedding equality against the matching
actual-uniform reference. Uniform cells still use C's unmodified int8 validator.
The real checkpoint test verifies byte-for-byte file hashes before and after
loading. No conversion, rewriting, shape-only acceptance or legacy-source edit
is performed. The pre-repair GREEN evidence is preserved separately from the
final dtype-repair validation and hashes.
