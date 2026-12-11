# Hybrid ISC-CI Workflow

December 11 final status: scientific completion passed. All 32 application
comparisons, 27 raw-grid cells, 108 hub-grid cells, 88 native integration cases,
12 pooling analyses, and 72 new fits are complete. Ten reports and eight figures
with CSV sources passed the final hash, coverage and original-scoring gates.
The latest preflight passed 115 tests. No component met all adoption criteria,
so conditional combinations/extensions were correctly not run. The progress
descriptions below are historical; publication is separately verified by
publication_complete.json, not inferred from scientific completion.

The bounded-statistics and novel-records engineering revisions preserve prior
sources, outputs and failures in addition to the original analytic-missingness
repair. The original wide aggregation exceeded the 6 GB RSS limit (9.95 GB);
chunked selected-column readers allowed a fresh bounded continuation without
resetting cumulative CPU accounting or raising limits. The novel-record repair
validates an existing candidate identifier instead of passing it twice to dict.
Neither repair changes scientific settings or retrains completed models. See
BOUNDED_STATISTICS_REPAIR.md and NOVEL_RECORDS_REPAIR.md.

Scope: the attached Computational Improvements Through Hybrid Modeling PRD,
Experiments3.1/3.2/3.3 and gated component combination. Not the whole mega PRD.
The historical study remains unchanged. This is implementation plus a long-running
scientific execution, not a claim of finished results at launch.

Execution checkpoint: the detached coordinator was launched successfully (recorded
PID43158). Production preflight passed100tests in10.16seconds. At the first live
check6/32context-application evaluations were complete; new full neural fits had
not started yet. Use status rather than these historical counts for current
progress. Resource usage in status is the last budget-check snapshot, not live
process telemetry. The scientific run and GitHub publication are not yet complete.

December11resume: the first run completed all32application comparisons, then
stopped on structurally undefined analytic predictions. A documented engineering
repair now preserves missing analytic cases and handles empty original-scorer
premise groups without relaxing neural QC. The108-test gate and first real-cell
smoke passed. Coordinator PID93914resumes through the explicit versioned registry;
the original registry and completed outputs are preserved. See
ANALYTIC_MISSINGNESS_REPAIR.md. No full-study publication is claimed.

Paths:

- Artifacts: ISC-CI_LLM_validation/artifacts/hybrid_improvements_20261210_v1/
- Reports: ISC-CI_LLM_validation/reports/hybrid_improvements_20261210_v1/
- Registry: registry.json; exact new fit list: fit_manifest.json.
- Audit choices: SCIENTIFIC_SPECIFICATION.md and ENGINEERING_NOTES.md.
- Frozen source/entry-point/dependency hashes: code_registry.json.

32existing frozen context checkpoints are reused.72new native fits are planned:
12ISC40intermediate encoders,36CI400intermediate contexts,24CI400pooling variants.
Both context/dependent layers remain128; semantic width64;1024episodes/epoch.
No paid calls, feature generation, labels, training-duration tuning or broad
architecture search. Conditional NOVA pooling and combined overlays require
the prespecified independent component gates. No failed gate is hidden.

The real-checkpoint application smoke and synthetic integration/pooling controls
passed. Initial native-prefix profiling projected2.07serial training hours, NOT
total analysis/evaluation time, at observed peak1.28GB. Profiles are retained and
resumed. Limits: one worker,6GBprocess RSS,25GBnew artifacts,48CPU-hours. Partial
progress survives interruption; restart only the coordinator, not separate jobs.

```bash
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage launch
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage status
tail -f ISC-CI_LLM_validation/artifacts/hybrid_improvements_20261210_v1/coordinator.log
```

Stages: application; synthetic integration; raw analytic reliability grid; targeted
ISC/CItraining; frozen-hub grid; native integration; collision enumeration; minimal
pooling fits; original human tasks; paired human/computational intervals; direct
interactions; independent adoption gates; conditional extensions; novel predictions;
numerical reports/eight figures; final hash/coverage/parity gates. References are
not retrained. Readouts/decoders use semantic supervision only, never human ratings.

Scientific completion: complete.json AND status.complete=true. Publication:
publication_complete.json after verified remote main. They are distinct. The
separate publication stage packages final Adam/RNGstates, memberships, predictions,
analyses and figure sources into verified Git LFSbundles. Intermediate states stay
local; previous dependency bundles at03cf649remain necessary for restoration.

Only after the scientific gate passes:

```bash
.venv/bin/python ISC-CI_LLM_validation/run_hybrid_improvements.py --stage publish
```

Publication refuses an incomplete study, changed frozen files, pre-existing staged
changes or non-main branch; never reset, rebase or force-push. It does not publish
credentials or unrelated workspace edits.
