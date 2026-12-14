# Mechanistic Foundations Workflow

This study is a new immutable successor to reference commit
e78936b9ebdeb40e7b516bded0a145f97faa3029, not a rerun of the whole mega PRD.
The attached implementation request is retained in the versioned artifacts.

## Reproduction

From the repository root, using the existing local environment:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage launch --publish-on-complete
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage status
```

Launch performs its own current-source preflight and code freeze, then profiles
actual retained training prefixes and six completed baseline probes. It refuses
the remaining sweep if the full registered upper-scope forecast exceeds the
unchanged limits. Partial results are resumable; neither the CPU ledger nor
scientific settings are reset. There is one active neural/probe fit and at most
two workstream worker processes. A/B/C start with independent offline evidence;
their fits share the lock. D depends on primary A--C, E on validated predictions.

Artifacts: `ISC-CI_LLM_validation/artifacts/mechanistic_foundations_v1/`.
Reports: `ISC-CI_LLM_validation/reports/mechanistic_foundations_v1/`.
All ten reports, twelve PNG/PDF figures, source tables and the HTML report are
completion-gated. A partial fit manifest or initial audit is not study completion.

## Exact Scope

Primary A: 120 new ISC40 fits, 24 reused native fits, 720 nested probe jobs.
B: 376 small readout fits; C: 16 matched hidden/label readouts. No reference
encoder/context model is retrained. B registers 32 exact-prefix 80-to-160-pass
sensitivities in separate directories. Conditional A scope is one strongest
intervention: at most 32 coherent/matched primary fits and 20 NOVA fits. D
selects at most two interventions without human outcomes: at most 16 CI400 fits
and 40 common-posterior readouts. No broad factorial sweep is authorized.

The quantitative specification and actual fit manifest take precedence over
descriptive progress counts. All schedules, positive-pair targets, auxiliary
exclusions and information access are explicit in the scientific specification.

## Statistical Details

Two training-corruption and two test-corruption realizations are crossed factors,
not four independent environmental replicates. Seeds/items remain paired.
Transfer N0 retains both N3-trained readouts as its zero-error reference. Its
training-draw resampling is paired across transfer conditions, while independently
generated evaluation-noise draws are not paired across different noise families.
Exact-vs-learned posterior and 80-vs-160-pass contrasts pair both noise axes.
Human uncertainty uses shared original item clusters and original scoring.
Rating mappings are cross-validated. Undefined statistics are never zero-filled.

The nonlinear probe retains the existing 16-tanh MLP and its scalar loss:
`0.5 * mean_squared_error + alpha * sum(weight_squared) / (2 * n_train)`.
Its analytic gradient is checked against finite differences. The optimization
change is explicit float64 L-BFGS-B with two fixed starts, not a hidden change
in effective regularization. Logistic and linear probes keep their corresponding
regularized objectives and train-only preprocessing.

## Preservation And Publication

Initial C and A audits have separately archived source snapshots. Final executed
sources are hash-bound to passed preflight. Historical inputs, code, reports,
models and archived Git branches are untouched. No API calls or new labels.
Only a fully complete verified study can publish. Archives are verified member
by member and stored in sub-2-GB Git LFS objects. Large direct report tables also
use LFS. SSH keepalives apply only to the publishing command. Publication never
force-pushes or overwrites preexisting staged changes.

## Summary Repair And Resume

Engineering revision `summary_resume_v2` fixes duplicate `model_seeds` metadata
in A's bootstrap summary. It changes neither the bootstrap estimand nor training,
stimuli, scoring, thresholds, feature inventories or schedules. The initial code
registry is retained; `active_code_revision.json` identifies the validated
successor. Preflight, finalization and publication use that active registry.

Before the repair, the original coordinator and B worker were stopped, original
sources/logs/gates archived, and completed outputs plus partial-prefix hashes
recorded. Completed results must remain hash-identical. Partial optimizer/RNG
checkpoints may advance only after recovery validation. The cumulative CPU ledger
is retained, including a conservative upper bound for the stopped worker's last
unaccounted interval. Recovery is activated only after the new regression passes:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage preflight
PYTHONPATH=ISC-CI_LLM_validation .venv/bin/python -m semantic_retraining.mechanistic_recovery --stage activate
.venv/bin/python ISC-CI_LLM_validation/run_mechanistic_foundations.py --stage launch --publish-on-complete
```

These recovery commands assume the pre-edit snapshot already exists. They do
not reset accounting or retrain completed B/C models or cached A probes.
