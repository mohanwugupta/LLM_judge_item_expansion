# V6 Semantic Structure and Cognitive Recovery

Reference: `81dce780ee6591fcd584a1e34277de427ad606d3`.
The attached specification is preserved in `PRD_V6_FOLLOWUP.md`.

## Scope and Current Outputs

New artifact/report roots under `ISC-CI_LLM_validation`:

- `artifacts/v6_followup_20261208_v1`
- `reports/v6_followup_20261208_v1`

Experiments1/2 run before new cognitive training. Thematic item diagnostics,
native argument-score parity, new connecting associations, fixed task-group
analyses, covariance samples and original human responses are saved separately.
Humans prefer argument2 on57/58 thematic items, limiting differentiation of
general preference changes from thematic sensitivity.

NOVA is pinned to `f79c0936fbdff695bf7d33d018b050603466b324`.
Actual release:787 distinct rows,8202 features,no missing values. No defensible
extra row has been identified to reconcile the paper title's786; retain the
release and report the discrepancy. Exact original-name matching covers297/350
ISC objects and258/293 ISC-CI names. No synonyms, plural stemming, or inherited
unverified aliases are silently substituted. NOVA task labels and53 missing
original objects remain prerequisites to a full original-domain training run.
Download reproduction (no credentials):

```sh
curl --fail --location https://raw.githubusercontent.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025/f79c0936fbdff695bf7d33d018b050603466b324/verified_matrix_cogsci2025.csv --output verified_matrix_cogsci2025.csv
```

## Cognitive Follow-Up

Experiment3:24 new ISC-CI fits. V5/V6 encoder-context crosses each use four
paired seeds and two cutoff variants. Human/V6 crosses use four seeds and
the primary cutoff only. Human encoders are the matched full350-object
epoch40 checkpoints, not the released encoder. Human contexts reuse the exact
established385-feature matrix. All other context inventories use the frozen
293-row projection and >=4 or >=1 retention. Original native sampling, zero
padding, architecture, Adam,400 epochs and scoring remain unchanged.

Experiment4:two independent nested25/50/75% completion sequences, exact V5/V6
endpoints, deterministic object x task x original-prevalence stratification.
Only sequence0/seed0 intermediate encoders and matched ISC-CI models train at
this stage. No optimal completion fraction is selected using human agreement.

Experiment5:five fixed independent seeds per global, K10-pool and margin-matched
K10 construction. Original V5 positives remain fixed. Margin nulls reuse the
previous symmetric constrained swaps, including projected multiplicity and
retention-stratum margins; finite chains are not asserted to be uniform or
independent stationary draws. Draw0/seed0 of each null type is prespecified for
local cognitive screening, not selected from human scores. Full four-seed
null/intermediate replication requires a documented follow-up decision.

Total new training:6 ISC40 encoders and30 ISC-CI400 models. Existing matched
V5,V6,human and randomized models are reused. Model initialization/seed and
original scorers retain the tested native parity. Crossed bootstrap effects
share item-cluster and seed draws across all four factorial cells. Individual
hidden coordinates are never averaged or aligned across networks.

## Local Screens

Frozen4000-cell stratified benchmark from explicit V6 proxy judgments. Object
and feature IDs are independently partitioned50/25/25; mixed partitions are
excluded and uncertain labels analyzed separately. Development thresholds target
95% positive recall; test outcomes never set thresholds. Compare local
DeBERTa NLI, Flan-T5-small, and Qwen2.5-0.5B-Instruct. Frozen weights/revisions
are recorded; no paid model calls. Local agreement inside K10 does not establish
screening recall outside K10. Public weights are excluded from publication;
download configurations and hashes are retained.

## Feature-First Pilot Authorization

The offline100-feature plan originally prohibited dispatch. The user then
explicitly authorized a separate10USD limit on December8. Record:
"yeah i grant a10 dollar limit". New scope:
`v6_feature_first100_20261208_v1`. The frozen plan remains historical evidence;
the new authorization is stored separately, not overwritten into that plan.

Expected1.3803USD, conservative8.975651USD for748 base requests:700 main
50-object requests covering35000 unique cells,plus48 order/batch requests
covering1600 repeated cells. Expected costs use the inherited surrogate-token
forecast; upper bound includes all-request adjudication and one retry per
phase. Strict provider counts and transactional reservations govern dispatch.

Existing shared ledger has99.17361725USD cap,88.09530125 settled and.087525375
reserved before this run,leaving10.990790625. No shared cap amendment/reset is
needed. All old rows/reservations remain unchanged; new run admission separately
enforces10USD. Unknown charges remain reserved; at most one bounded replacement
per phase uses the prior approved recovery infrastructure.

Execute checks before main; report consistency rather than revising prompts or
labels using outcomes. Every requested object must have an explicit positive,
negative or uncertain status. Omission/parse failure stays missing. No original
matrix changes or cognitive training from these new labels are authorized.

## Reproduction and Monitoring

```sh
PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_v6_followup.py --stage preflight
PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_v6_followup.py --background --publish-when-complete
PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.v6_followup_collection --background --live
```

The final command is paid and only authorized for this frozen10USD pilot.
Do not duplicate active jobs. Follow-up training/controller: `status.json`,
`launch.json`, `run.log`, `logs/`. Paid pilot: `feature_first_collection/status.json`,
`phase.json`, `run.log`. Collector receipts/SQLite are in the existing local
non-CloudStorage runtime; the live ledger is never committed.

Offline controller does not initiate API collection. Completed follow-up
publication excludes downloaded model weights, live ledger, credentials,
raw provider receipts and redundant epoch optimizer snapshots. Results remain
local if validation/history/publication gates fail. No further production
collection, architecture sweep, or automatic intermediate replication follows.

## Amendments and Current Limitations

The actual local follow-up controller was launched WITHOUT automatic publication:
safety review requires explicit approval for this new upload scope. A question
has been sent to the user. Do not treat the preceding publication command as
proof of authorization or a completed push.

The feature-first run exhausted two network attempts on six batches and stopped
with34700/35000 cells labeled,300 explicitly missing, and.764302USD accounted
(including.028932USD reserved possible charges). No third attempt was sent.
Offline analysis may describe this partial sample but must not claim complete
coverage or interpret missing/uncertain cells as negatives. Further recovery
requires an explicit amendment to the bounded retry policy, still under10USD.

NOVA exact strings are not independently verified senses. A conservative
`experiment2_identity_sensitivity` supplement excludes known polysemous names
and original objects lacking verified identity metadata, while preserving the
initial297-name intersection as a sensitivity analysis. In particular, original
`plane` is a tool but NOVA's profile contains aircraft properties. The supplement
records flags and both strict geometry and raw human-judgment comparisons;
no near-synonym substitution or model training is performed.

The report renderer requires `tabulate==0.9.0`; it was installed in the root
environment without changing scientific package versions. Complete dependency
specification: `ISC-CI_LLM_validation/requirements-v6-followup.txt`. Public-model
weights remain in the local artifact external/ directory and are not uploaded.

### One-Time Retry Amendment

The user subsequently approved one more attempt for the six failed batches,
still within the existing10USD run cap. No new budget is granted. Use
`semantic_retraining.v6_followup_retry --live` with the validation directory on
PYTHONPATH. The frozen six original payloads each receive at most one additional
paid call; HTTP timeout is300seconds, not a change to model/prompt/token limits.
No further retries or automatic adjudication occur. Existing reservations and
source artifacts are preserved. Recovery overlays and analyses live in
`artifacts/v6_followup_20261208_v1/feature_first_retry_20261208_v2` and
`reports/v6_followup_feature_first_retry_20261208_v2` respectively. The initial
partial-data summaries remain valid historical snapshots, not the latest data
if this recovery succeeds. Upload approval remains separate and pending.

Retry outcome:all300 missing cells recovered with exactly6new calls. Complete
pilot now has28575negative,4710positive,1715uncertain and0missing labels.
Accounted total.7683235USD includes.028932 reserved possible charges and remains
under the original10USD cap. Regenerated analyses in the retry report directory
supersede the initial partial-data analysis for current pilot conclusions; the
old snapshots remain unchanged. No further collection or automatic adjudication
is authorized or launched from the unused balance.
