# Evaluation Resume

## Observed Stop

All 212 unconditional native fits and workstreams A/B/C completed. D failed
because anonymous dictionaries lost the original context item's index used by
the frozen LCA seed. E completed 13 readouts and trained the fourteenth through
80 passes, but failed argument-scorer parity before its completion marker.
For E3_B0_context_seed0_known, induction error was zero; phenomena error was
approximately 0.000012, above the unchanged 0.00001 tolerance. The upstream
helper scores entire premise-count groups; the reusable scorer uses batches
of 512. Float32 matrix multiplication depends slightly on batch partitioning.

## RED / GREEN

- Initial RED: four failed, one passed; missing recovery implementation and
  loss of the named Series were detected.
- Recorded RED after adding the recovery utility: two failed, three passed;
  dictionary input and the original-registry-only verifier still failed.
- Completed-workstream RED: one failed, 11 deselected; rerunning a completed
  workstream attempted to rewrite its analysis.
- Validation-record RED: one failed, four deselected; the passed successor
  gate needed its own immutable archive rather than a mutable preflight path.
- Targeted final GREEN: 72 passed in 4.26 seconds.
- Stable source-bound full preflight GREEN: 311 passed, two unchanged upstream
  pandas warnings, 30.32 seconds; no source changes during the tests.
- Actual failed checkpoint, rowwise inference, unchanged upstream scorer:
  induction 874 arguments and phenomena 4,006 arguments both pass with maximum
  absolute error exactly zero. No optimizer update was used for this check.

Raw RED/GREEN and actual-checkpoint parity logs are under the new study's
`validation/recovery/` artifact directory. Full source-bound gate records are
archived under `validation/preflight/` and the successor revision directory.

## Bounded Repair

D now passes the original named Series, retaining the existing item identity,
random seed, stimuli, scoring and explicit undefined-support treatment.

For unfinished E behavioral evaluation only, RowwiseInference calls the same
frozen network and readout one row at a time. It does not mutate or cast weights,
change padding, labels, thresholds, supervision, losses, optimization, or the
upstream scoring helper. Both scoring paths now use identical float32 operation
shapes. Computational readout predictions retain the original batched path.
The 13 completed readouts and their previously validated outputs are not rewritten.

Original registered sources and failure logs are copied into
`engineering_revisions/evaluation_resume_v1/original_sources/`. The original
code registry remains unchanged. An explicit successor registry binds the
current passed preflight and its source hashes to those snapshots and 11,149
retained completion/output/checkpoint hashes, including the failed readout's
80-pass optimizer state. A/B/C complete markers are verified and skipped rather
than regenerated. The cumulative resource ledger is not reset.

## Reproduction

From the repository root:

```sh
.venv/bin/python -m pytest -q ISC-CI_LLM_validation/tests/test_environment_interactions_recovery.py
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage status
```

The recovery snapshot and activation were explicitly run through
`semantic_retraining.environment_interactions_recovery.snapshot()` and
`activate()` after the RED/GREEN sequence, in that order. They are immutable
audit operations, not commands to reset sources or completed work.

Resume only when no coordinator owns the existing lock:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage launch --publish-on-complete
```

This resumes the original frozen batch, including its already-registered
conditional C6 gate (at most 12 additional fits if triggered), not a new sweep.
Scientific completion and publication remain separate verified milestones.

## Source-Manifest Successor V2

The first resume attempt stopped before dispatching scientific jobs because
D/preparation/manifest.json correctly retained its original implementation SHA.
The evaluation_resume_v2 successor preserves v1's registry, all archived original
sources, and the unchanged D manifest. Source verification accepts an old code
SHA only if it is in the immutable original code registry, the current source
matches the tested active successor registry, and the original bytes exist in
the verified snapshot chain. Input data and unknown hashes cannot use this rule.
The active pointer records the verified predecessor; neither registry is replaced.

Additional RED tests demonstrated rejection of unrecognized source/data changes,
missing successor-chain support, and omitted archive-bound source logs. Final
targeted GREEN: 75 passed in 3.70 seconds. Final stable full preflight: 314 passed,
two unchanged upstream warnings, 30.46 seconds, no source changes during tests.
The earlier 311-test gates above remain historical evidence, not the active gate.

AST comparison against the original saved sources verifies that fit_readout,
LearnedQueryReadout, LearnedQueryAdapter, readout_jobs, D policy, prepare,
bridge_structure and fit_job are unchanged. The corresponding log is saved in
validation/recovery/scientific_code_parity.log. Source/provenance logs bound by
engineering registries are mandatory publication members even if ordinary
runtime-log filters would otherwise exclude them.
