# Functional And Predictive Foundations V1

This is a successor to committed mechanistic study `1cf236d8f3b02710b29d891a09b840e0de352468`.
It preserves the old studies, matrices, model weights and predictions. It makes
no paid calls and collects no new labels, features or behavioral responses.

## Scope

- A: 192 fixed common-controller fits, two environments, six existing frozen
  representations, four paired controller seeds, two object/task splits, two
  head families. Conditional R0/R3 NOVA follow-up: at most 32 more controllers.
- B: 96 new 80-pass application readouts, 328 reused readouts, 424 inference
  cases. Independent error draws and all prospective prediction records are
  frozen before scoring new test outcomes. No new ISC or ISC-CI training.
- C: original-source audit of Han and Bhatia data, exact sampler identity and
  prospective designs. Previously used arguments cannot count as new validation.
- D: prespecified conditional native-query diagnostic, no new fits.
- E: source-backed historical ledger, ten new/revised figures and HTML synthesis.

Human encoders keep all 350 original objects, 2,541 semantic features and original
auxiliary supervision. The 228-object matched downstream test is not Stage 1
pretraining. The existing V6 encoder has its verified 277-object provenance.
A's analytical controls use all-target matched inputs; B's historical contextual
PCA/SVD provenance is separately labeled, not assumed identical to A's controls.

## Commands

From the repository root, using the existing training environment:

```bash
.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-functional-predictive.txt
.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage profile
.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage launch --commit-on-complete
.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage status
```

Prepare audits and source-binds inputs. Preflight runs the complete new test
suite plus the previous relevant regression suite; it preserves each attempt.
Profile retains real epoch-1/pass-1 prefixes and checks the full-scope resource
forecast, including conditional maxima. The code registry is immutable after
profiling; do not edit registered sources while a run is active.

Launch reuses the existing subprocess coordinator, one neural-fit lock and two
analysis workers, with caffeinate on macOS. It is offline after the explicitly
archived public-source audit. Failed workers are recorded, not marked complete.
Rerunning resumes the optimizer/RNG prefixes and reuses completion-bound results.
Stopping a process never authorizes resetting source or resource ledgers.

Use `--stage run` instead of `launch` for foreground execution. `--stage finalize`
is idempotent after completion and verifies existing outputs rather than
regenerating timestamped PDFs. `--stage publish` verifies completion, builds
bounded LFS archives and makes a scoped local commit. It does not push to GitHub.

## Locations And Safeguards

- Artifacts: `ISC-CI_LLM_validation/artifacts/functional_predictive_foundations_v1/`
- Reports: `ISC-CI_LLM_validation/reports/functional_predictive_foundations_v1/`
- Progress: `coordinator.log`, workstream `status.json`, CLI `--stage status`.
- Resource ceilings: 48 checked CPU-hours, 6 GB RSS/process, 25 GB new artifacts,
  including reports and publication archives. Prior resource records are intact.
- Each bootstrap keeps neural seeds separate from independent environments.
- Conditional unavailable/deferred cells are explicit, never scored as zeros.
- A archives exact task-relevant float32 predictions and full controller states;
  irrelevant-cell probabilities can be reproduced from those states.
- B saves item-level query predictions, frozen risk forecasts and paired
  episode/query bootstrap samples in addition to condition-level summaries.

The original Han MIT repository and CC-BY4.0 Zenodo archive describe the same
study. Original Bhatia code, public workbooks and published predictions exist.
Their eligibility depends on source/item independence, supported object identities
and sampler cardinalities, not on a missing-code assumption. No new human outcome
values are used to improve stimulus coverage or choose a model.
