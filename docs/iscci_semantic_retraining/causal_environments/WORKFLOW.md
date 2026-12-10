# Causal Environments A/B

This is a new, immutable study. It does not change previous training pipelines,
feature judgments, human data, models, or reports. See SCIENTIFIC_SPECIFICATION.md
for preregistered-style hypotheses, gates, unavoidable matching tradeoffs and
limits of interpretation.

## Commands

```bash
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m semantic_retraining.causal_study --stage preflight
.venv/bin/python -m semantic_retraining.causal_study --stage prepare
.venv/bin/python -m semantic_retraining.causal_study --stage offline
.venv/bin/python -m semantic_retraining.causal_study --stage profile
.venv/bin/python -m semantic_retraining.causal_study --stage launch
.venv/bin/python -m semantic_retraining.causal_study --stage status
```

`launch` detaches a two-worker, no-provider coordinator and uses caffeinate on
macOS. It refuses a second live coordinator; a file lock additionally prevents
concurrent queues. To resume after the process ends, rerun launch. Completed fits
are verified and skipped; incomplete models resume their last optimizer/RNG
snapshot. No exact guarantee is made for updates after the most recent snapshot.

Artifacts: `ISC-CI_LLM_validation/artifacts/causal_environments_20261210_v1/`.
Reports: `ISC-CI_LLM_validation/reports/causal_environments_20261210_v1/`.
Read coordinator.log, pipeline_status.json and status.json for live progress.
Individual subprocess logs are under artifacts/logs. A report command refuses
to mark the study complete unless every planned training and evaluation job has
finished. Final scientific interpretation must be reviewed against the numeric
contrast tables; generated report scaffolding is not a substitute for that review.

## Fit Scope

A0/A1 references:8new CI models. A2/A3/A4/A5:3valid independent matrices per family,
4paired seeds,48new CI models. B1/B2:3matrices per family,4seeds,24new ISC models
and72new CI models across ISC-only, CI-only and BOTH localizations. Actual V6 and
historical random references reuse8models only after checking exact training
parameters, encoder tensors, matrix/object/feature ordering and checkpoint hashes.

Conditional information contrasts have insufficient valid independent draws;
advanced nulls fail matching gates. Do not train those matrices or relax the gates
based on human performance. V6/NOVA selection-principle replication is gated after
the primary human study and must not be described as already performed.

## Publication

Do not push incomplete empirical results as a completed study. Once complete,
verify input/checkpoint hashes and scorer parity, inspect figures and synthesis,
package large ignored artifacts using the existing byte-verified LFS archive
workflow, then commit/push code, source tables, reports and reproducibility
manifests. No automatic git publication is part of the background trainer.
