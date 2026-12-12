# Shared Pipeline RED And GREEN

Actual RED collection failures preceded sampling and shared-study implementation
(missing modules, exit 2). Initial GREEN: eight tests, followed by native
nonuniform resume/prefix parity (nine combined tests). A metadata serialization
RED exposed numpy.bool_ in policy records; explicit Python booleans passed GREEN.

Pipeline RED preceded implementation (missing module, exit 2). Further RED cases
demonstrated a false completion claim with pending jobs, zero-update retiming of
already measured prefixes, completed-study reexecution, and a missing gated
publication option. GREEN now preserves failure isolation, checks actual fit
completion, reuses original profile timings, verifies completed outputs without
rerunning them, and publishes only after completed-manifest verification.

Sampling resume RED demonstrated missing prior/state binding validation. GREEN
requires prior SHA, seed, condition identity and exact state SHA to match. The
original measured two-epoch prefix is attested only by exact weights/metric replay;
the first already completed CI400 checkpoint retains its original bytes/provenance.
Future milestone bindings are saved without changing the native optimizer, model,
loss, sampler arrays or RNG. Early source bytes are preserved in
`A/initial_execution_sources/` rather than being retrospectively replaced.

A further RED proved that checking weights/metrics alone could accept a corrupted
RNG state. GREEN compares the complete native state recursively: weights, metrics,
Adam, Python/NumPy/Torch RNG, sampling counts, epoch and signature. Milestone/epoch
mismatches are also rejected. The actual initial human two-epoch prefix passed
full attestation. The one already completed V6 A2/seed0 model was independently
replayed through400 only as validation, not a new condition: all state contents
matched exactly, its checkpoint/state bytes were unchanged, and 117.888087 CPU
seconds were separately recorded and charged to the shared resource counter.
Its evidence is `A/legacy_prior_attestation.json`. No additional reference model
was retrained, no behavior rerun for this attestation, and no new seed was added.

Publication RED exposed discarded validation logs and discarded checkpoints that
were still required by completion manifests. GREEN retains validation/tdd logs,
scans them for credentials, includes every bound artifact even when it is an
intermediate checkpoint, and refuses missing bound files. Tests do not loosen
scientific gates or silently zero-fill undefined results.

Initial broad GREEN: 243 tests passed with two unchanged upstream pandas warnings.
The final count and exact commands/stdout are preserved in preflight.json. RED
excerpts here record actual executed failures; workstream-specific full logs and
source hashes are preserved alongside their respective TDD evidence.
