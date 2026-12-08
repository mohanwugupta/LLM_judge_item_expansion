# V6 Full-K10 Completion Pilot

## Authorized Scope

On2026-12-08 the user authorized the full K10 collection with one initial judge,
first setting a10-dollar cap and then increasing the **total run cap to15 dollars**.
The15 dollars includes smoke tests,primary judgments,automatic adjudication,
retries,and unresolved possible charges. It is not15 in addition to10.

Use the frozen NLI-consolidated V5 inventory:350 original objects,12,715 features,
147,384 eligible missing associations,6,063 batches of up to25 features. No
100-feature subsampling. Retrieval reuses the frozen original-name+category
MiniLM embeddings and exact K10 candidate masks from the offline feasibility
analysis. A fixed-seed round-robin order covers all objects before moving deeply
into any one object's batches;within-object feature order remains ascending.

One Luna initial request per batch. A batch with any explicitly uncertain cell
receives one same-model adjudication request with the original evidence and the
first response. This is not independent human validation or a three-judge panel.
Same model,original frozen proposed prompts,provider-default sampling,low
reasoning,standard service tier,explicit positive/negative/uncertain JSON.

## Safety and Accounting

Reuse existing HostedClient transport,provider input-token counting,
parse_api_response,Journal reservation/settlement,amend_cap,SQLite local runtime,
credential loader,and atomic/frozen JSON helpers. All paid requests are counted
by the provider and reserved before dispatch;no offline surrogate authorizes
actual spending. Actual reported input/output usage settles at the existing
conservative input.125/M and output.50/M rates,with reasoning included in output.
The official model page was rechecked2026-12-08 and matched these stored rates.

The authoritative shared ledger is the existing symlink-resolved local ledger,
not a new or reset copy. Before amendment the old cap was87.81508975 with
84.086091875 settled and.087525375 still reserved. The new shared ceiling is
prior accounted spending plus15,99.17361725,not old cap plus an unnecessary
extra15. The standard amendment backs up the ledger and hashes every old job
before/after. No historical liability is released or overwritten.

New run-limit/membership tables in that same ledger enforce15 transactionally
under concurrent callers. Reservations check both the shared cap and all of this
run's settled/reserved jobs in the same exclusive transaction. A covering
cost/bound index avoids repeatedly scanning multi-gigabyte request bodies;it
does not change any old scientific or accounting records. Scope limits are
durable,not an in-memory estimate or a second independently spendable ledger.

Only one paid replacement per phase is possible. Invalid/truncated responses
retain their paid receipt and use the second logical attempt. Eligible network
uncertainties retain the original full reservation with an explicit quarantine
audit;the original call is never resent. Attempt1 exhaustion permits no third
attempt. Unrecognized accounting,model identity,tier or token-envelope problems
stop admission. Free input-count transport gets at most three network attempts.
Resume reuses completed requests exactly and recovers already saved receipts
before considering a replacement.

An initial12-batch plumbing smoke checks provider counts,identity,usage,tier,
finish status and exact requested ID coverage. Its receipts are reused by the
full run,not paid twice. A smoke completeness failure prevents full production.
Explicit uncertainty is allowed;missing/duplicate IDs are invalid,never negative.

If the cap cannot reserve another request,the collector stops admitting work,
drains submitted work,and saves partial results. It does not promise completion
under15. A batch waiting for adjudication remains pending,not falsely finalized.
Unrecoverable primary failures remain missing;failed adjudication retains valid
primary judgments with an explicit adjudication-failed flag.

## Outputs and Reproduction

Repository output:
`ISC-CI_LLM_validation/artifacts/semantic_retraining_v6_k10_collection_20261208_v2/`.
Active receipts and resumable SQLite unit results live outside Box under the
existing local ledger's parent tree;`collection_config.json` records the exact
runtime path. The output preserves original feature IDs,descriptions,all V5
aliases,object metadata/uncertainty,unit mappings,prompt/source hashes,initial and
final statuses,adjudication flags and run-specific budget reports.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/v6_completion_collection.py --stage prepare
OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/v6_completion_collection.py --stage preflight
OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/v6_completion_collection.py --stage amend-budget --live
OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/v6_completion_collection.py \
  --stage run --live --workers 16 \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

The credential loader reads the previously authorized.env literally and never
logs its contents.
Rerunning the identical run command resumes without charging completed requests
again. Do not alter frozen scripts,prompts or source data while a collection is
active. Changing scientific settings requires a new version,not editing receipts.

For unattended operation,the same scoped collector can be started as a detached
logged job,followed by offline summary only if collection is complete:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/v6_background_collection.py \
  --start --live --workers 16 \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

Do not start a second foreground collector while that job is active. The
background launcher checks its recorded PID;the collector also holds an
exclusive nonblocking runtime lock. `background_launch.json` records PID/log
and command hashes,`background_status.json` records the current phase,and
`background.log` contains progress/errors. No launch receives a new budget.
The worker does not automatically restart a fatal safety halt or launch any
new scientific experiment. If budget-limited or stopped,partial results remain
available and no incomplete matrix is silently passed into training.

The separate offline summary script is:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
.venv/bin/python ISC-CI_LLM_validation/v6_completion_results.py
```

It writes a new versioned report with item outcomes,positive yield by original
prevalence,singleton/shared-feature changes,a presence-only union and a separate
explicit state matrix,figures,and original350x2541 human feature-RDM comparison.
Zeros in presence-only outputs do not imply verified negatives. Uncertain,
missing and unjudged cells remain separately encoded;no automatic training
handoff is made. This analysis cannot establish missed-positive recall without
judgments outside K10,or demonstrate ISC/ISC-CI behavioral recovery.

## TDD

Collector missing-module RED0.19s ->5 GREEN0.57s;extended caller replay,fatal
identity,unknown-charge and no-dispatch-on-budget-denial tests ->9 GREEN0.56s.
Collection preflight combined collector/feasibility:19 passed0.44s. Tests prove
concurrent independent journal instances cannot overspend the run cap,old jobs
remain intact,and settled response replay does not re-dispatch.

Results-analysis missing-module RED0.63s ->combined12 GREEN1.83s. Tests verify
only explicit positives add new presence,original matrices are untouched,
uncertain/missing differ from negatives,and duplicate/unknown IDs or attempts
to overwrite original positives are rejected. No model training is part of
either script.

Before any paid calls,a resume regression test caught that the frozen smoke
record must retain its original cost snapshot after later production spending.
RED1failed/9passed0.63s;the gate now validates immutable settings but does not
overwrite the original smoke budget. The final runner usesv2;v1 contains only
preparation and the shared15-dollar budget amendment,no paid collection. V2
reuses that shared allowance rather than adding another15 dollars.

Live smoke:12 complete batches,22 paid requests including adjudication,
.00849125 conservative accountedUSD,no invalid batches. An initial8-worker
session was drained and resumed at16 workers without changing scientific
settings or paying again for saved requests. All176 initial receipts replayed
under the same scope;the retained smoke budget remained unchanged. The live
collection was subsequently detached,again reusing683 preserved receipts and
374 completed batches,.25995825 accountedUSD at cutover,zero unresolved sent
requests. These are progress observations,not final results.

## Completed Result and Publication

All6,063 batches and147,384 associations completed with0failed batches.
10,570 requests settled at4.009209375 accountedUSD,with no outstanding run
reservations. Outcomes:50,495positive,85,272negative,11,617uncertain,0missing.
Singletons10,307->4,495;raw human feature-RDM Spearman.3715->.6061.
These are descriptive input-geometry results,not demonstrated ISC/ISC-CI
behavioral recovery. No training or follow-up collection was launched.

Reports and figures are tracked in
`ISC-CI_LLM_validation/reports/semantic_retraining_v6_k10_collection_20261208_v2/`.
The Git LFS archive
`ISC-CI_LLM_validation/inputs/v6_completion_20261208_outputs.tar.gz`
contains completed V6 feasibility artifacts,collection preparation/amendment
records,full item predictions,and the stopped runtime's raw receipts and unit
results. A separate read-only publication accounting extract covers only this
run's jobs and validates their saved receipts against the authoritative ledger.
The live shared ledger,7.3GB historical backup,credentials,and environment are
excluded. This archive is data/provenance,not another spendable ledger.

```bash
git lfs pull --include='ISC-CI_LLM_validation/inputs/v6_completion_20261208_outputs.tar.gz,ISC-CI_LLM_validation/reports/semantic_retraining_v6_k10_collection_20261208_v2/*.csv' --exclude=''
tar -xzf ISC-CI_LLM_validation/inputs/v6_completion_20261208_outputs.tar.gz -C ISC-CI_LLM_validation
```

Extract into a fresh checkout,not over modified local experiment files. The
archive-root runtime directory is an offline snapshot;do not launch another
collector or restore old ledger caps from it. Original V5/full-domain inputs
are in the previously published archives. Historical manifests retain absolute
paths and need path remapping when auditing on another machine.
