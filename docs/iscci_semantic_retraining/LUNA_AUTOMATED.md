# Automated Luna Stage 1 Collection

Date: 2026-11-23. Supersedes v1 **production instructions**, not historical
results. Revised offline preflight passes. No paid production or training was
executed during implementation.

## Identity Audit

The 26 review flags came from the 350-to-293 ISC-CI crosswalk, not missing Stage 1
objects. Free generation does not need that crosswalk. The audit completed before
implementation is in `AUTOMATED_OBJECT_SCOPE_AUDIT.md`.

Use original ID, index, name, category and size from all 350 source-derived rows.
A metadata-only Luna pass records inferred meaning, confidence, evidence,
alternatives and uncertainty. Original names remain in every stimulus. Numeric
suffixes, parentheses, low confidence or a proposed lexical correction trigger
an explicit category/interpretation clarification in the user message. System
prompts remain unchanged. Clarified trials are identifiable, not claimed to be
verbatim unclarified trials. Source `bowl` in weapons is never silently changed
to `bow`. Human features/behavior are never used to resolve identities.

After two known-invalid resolver responses, retain the literal name/category,
confidence zero and uncertainty. No approval is requested. Uncertainty is not
verified correction. A later transfer to ISC-CI may need a separate crosswalk;
collection/training here stay in the original 350-object domain.

## Automatic Stages

1. Resolve 350 metadata records automatically.
2. Generate **42,000 responses**: 350 objects x six V3/V3.1 A/B/C prompts x 20.
3. Export six count/source-only binary matrices. Retain exact-phrase features,
   including singletons; normalize case/whitespace/terminal full stops only.
   No embedding merge, frequency cutoff or manual consolidation is applied.
4. Classify all unique descriptions, batches of eight, into reconstructed **33
   classes**, including Associated object. Original unpublished numeric task-ID
   correspondence is not claimed.
5. Automatically adjudicate initially uncertain/out-of-inventory labels using
   the same definitions. Preserve both assignments/explanations, disagreement,
   raw receipts and uncertainty. Invalid adjudication retains the provisional
   initial label with an error. Labels never become human-validated ground truth.
6. Run automatic QC and publish the training handoff only if complete/consistent.
7. An explicit training command calls the pinned original ISC class and its
   actual training method. No human-review/approval file is required.

Existing Luna settings remain: `gpt-6-luna` alias, Responses API, low reasoning,
strict JSON, generation output envelope 700 and classification/adjudication 2048.
No temperature/seed is sent because the endpoint does not support them. Stored
Qwen-style seeds are bookkeeping, not paired RNG. The existing hosted condition
is distinct from Qwen and not an immutable-snapshot replication. No scientific
setting was reduced to fit the cap; Qwen data/scripts are unchanged.

## Quality and Training

`quality_control.json` reports coverage, missing/invalid responses, object
uncertainty, zero-feature objects, singleton associations, feature consistency,
task uncertainty, out-of-inventory labels and adjudication failures. Uncertainty
is reported rather than becoming a human-review gate or feature-removal rule.
Semantic contradictions are not verified or repaired by lexical QC.

QC checks all 350 IDs/order, 20 unique valid responses per object/condition,
catalog identity, task coverage/provenance, and **every count/binary matrix cell
against saved responses**, as well as stage protocols and file/database hashes.
Missing responses are never filled with zeros. A complete source-only zero means
**unmentioned**, not an adjudicated negative. Incomplete/empty matrices cannot
enter ISC; a correctness failure is a machine-readable technical stop, not a
request for annotation. Training rechecks QC and frozen handoff checksums.

Training retains 350 object inputs; 33 semantic plus original size/category/name
tasks; all 355 original auxiliary outputs; original category rules (including
insects as `other`); biased sigmoid ISC 64-hub/16-task/128-dependent architecture;
mean BCEWithLogits; Adam .05; shuffled batches 64; 30 epochs; four seeds 0..3.
The original `ISCModel.train` is used directly, not reimplemented. Only semantic
inventory/groupings change. The adapter retains the previously approved complete
feature targets on positive object-task pairs, **not** the original terminal-ID
parsing bug; this explicit data-adapter distinction is recorded in each protocol.
The original trainer is unchanged. Outputs include checkpoints and 350x64 hubs.

The source must be installed at the configured upstream path with pinned hashes
and original ISC dependencies. Large unmerged inventories can require substantial
CPU RAM; loss/sampling are not modified to reduce it. Completed seeds are verified
and skipped; concurrent training is locked. Training is separate from ISC-CI and
human evaluation and is not implicitly started by collection commands.

### Approved Training Cohort (2026-11-24)

After collection finished and QC passed, the investigator explicitly authorized
training and approved inclusion of the matched full-human comparator. The train
command now fits **28 models**: seeds 0,1,2,3 for each of six Luna source-only
matrices and `human_stage1_350_original_tasks_fulltargets`. The latter uses all
350 original objects, 2,541 semantic plus 355 auxiliary outputs, 36 original
numeric task IDs, all 7,057 original ordered patterns, and the approved complete-
target correction (37,683 semantic positives, no empty semantic targets). Its
task assignments are the original annotations, not Luna classifications.

This follows `STAGE1_DATASET_CORRECTION_PLAN.md` and the subsequent automated
350-object protocol, not the older PRD's reduced-293/semantic-only proposal.
The ten literal-release human fits remain untouched as replication references;
the new corrected baseline is a matched scientific comparison, not a claim of
literal replay of the released parsing defect. Luna task classes remain the
automated 33-class reconstruction, not verified original numeric equivalence.

Training uses the existing command, without API credentials or paid requests:

```bash
.venv/bin/python -u -m leuven_expansion.luna_automated --stage train
```

New files are under the current local run's `training/<condition>/seed_<seed>/`:
`protocol.json`, `model.pt`, `semantic_representations.npz`, `learning_curves.json`
and hash-verified `complete.json`. A 28-entry `training/summary.json` is written
only after the whole cohort finishes. Progress is printed at each seed's start
and completion. Every exported hub is 350 x 64. The original trainer's logged
BCE has reversed arguments and is labeled as such in the curves; `final_bce`
is the ordinary full-output BCEWithLogits. Native positive-recall curves include
both semantic and auxiliary positives. Fixed 30 epochs do not imply convergence
or successful prediction of human behavior. Checkpoints are frozen before any
external behavioral evaluation; this command does not launch ISC-CI training.

All 1,050 auxiliary target patterns were checked against the released loader.
The human comparator preserves original row order; new Luna datasets retain
the approved positive object-task construction. Their different pattern counts,
feature counts and loss proportions are disclosed, not equalized by changing
the native training schedule.

## Budget Amendment

The **same** `artifacts/isc_stage1_luna_budget/accounting.sqlite3` now has a $50
**total**, not additional, cap. Amendment `20261123_user_total50` updates cap
metadata in an exclusive transaction and appends authorization/evidence. All 40
prior jobs and $0.004283 conservative accounted spend remain unchanged; zero
unsettled reservations; **$49.995717 remaining**. Repeating it is idempotent.

Ordered job-row hashes before/after:
`30cb9249b9f547fb06548435e1f7aeb2324a0ac4d74d037bc4910b702f4d8c02`.
Pre-amendment SQLite backup SHA-256:
`54dc8b6b21c30630c4215e2383ee7ec631e1bc43a7a633a721fe35a1679fe1cf`.
The appended event/external JSON contain these hashes, authorization, timestamp,
prior charges and backup path. The $25 policy and smoke artifacts remain intact.
The original v1 code was archived before shared-code edits:
`artifacts/isc_stage1_luna_collection_20261123_v1/source_snapshot_before_automation.tar.gz`.

| Component | Expected Additional USD | Strict Worst-Case Additional USD |
|---|---:|---:|
| Resolution | 0.044625 | 0.7896 |
| Generation | 3.803042 | 98.7000 |
| Classification | 2.099063 | 158.7600 |
| Adjudication | 0.491813 | 158.7600 |
| Known-invalid retries | 0.128771 | 417.0096 |
| **Total** | **6.567313** | **834.0192** |

Expected cumulative spend is **$6.571596**, including old smoke. This planning
scenario assumes 30,000 unique features, 20% adjudication and 2% retries. It uses
only 18 observed generation responses and one two-feature classification batch;
resolution costs are assumed. This is **not a completion guarantee**. The forecast
records observations/assumptions. Worst case allows 420,000 unique features,
all labels adjudicated, 16,000 input tokens, maximum outputs and two attempts.

Worst case is **not funded**; preflight exposes this without changing scientific
settings. The $50 transactional reservation cap controls dispatch and preserves
partial results at exhaustion. Input accounting uses $.125/M, output $.50/M,
ignoring cache discounts. These are conservative accounted bounds, not invoices.
The guarantee assumes provider pricing/envelope compliance; violations halt.

There are no hidden transport retries or response caches. Independent samples
have distinct logical IDs. Completed responses and already-paid invalid attempts
replay locally on resume, with at most two known-response attempts. An unknown
provider outcome keeps its full liability and **halts without resending**.
Provider/accounting reconciliation may require evidence; that safety exception
is not a scientific human-annotation stage and cannot safely be bypassed to
promise unattended progress after an unknown charge.

Use exactly one shared ledger host/checkout. Independent copies cannot enforce
a project-wide cap. Never delete/reset the ledger or clear financial holds merely
to continue. The retired v1 CLI expects $25; do not use it for new production.

## Commands

Config: `configs/stage1_luna_automated.json`.
New output: `artifacts/isc_stage1_luna_automated_20261123_v2/`.
First three commands are offline. The amendment is already applied and safe
to repeat. Use an environment with the existing collection/ISC dependencies.

Install the complete local environment with **Python 3.11**. The root requirements
include the existing pinned ISC stack and the Luna JSON validator; later
classification imports also need torch through shared validation helpers.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
source .venv/bin/activate
```

If `.venv` already uses Python 3.14, preserve it under another name before
creating the Python 3.11 environment. Do not upgrade the scientific pins merely
to accommodate Python 3.14. The separate historical
`ISC-CI_LLM_validation/.venv` does not need to be modified.

Use `.venv/bin/python` for the commands below, or activate `.venv` first. No
`PYTHONPATH` overrides or packages from another environment are required.

If startup reports `ModuleNotFoundError: No module named 'jsonschema'`, install
the validator into the **same Python environment** used to launch collection:

```bash
python -m pip install jsonschema
python -c "import sys, jsonschema; print(sys.executable); print(jsonschema.__file__)"
```

Use `python -m pip`, not an unrelated `pip` executable. If using an explicit
Python path to launch collection, use that path for installation and verification
too. This import failure occurs before API dispatch. Installing the dependency
does not reset the ledger or change the frozen collection protocol. Afterward,
rerun offline preflight and then the same production command to resume.

```bash
python -m leuven_expansion.luna_automated --stage prepare
python -m leuven_expansion.luna_automated --stage amend-budget
python -m leuven_expansion.luna_automated --stage preflight
```

Production, **not executed during implementation**:

```bash
python -m leuven_expansion.luna_throughput --stage run --workers 16 --live \
  --env-file /path/to/abstract-task-feature-space/.env
```

This proceeds through resolution, full generation, initial classification,
adjudication, QC and matrix publication. Repeat the same command to resume
without duplicate charges. It refuses changed code/config/protocols under the
same run. Partial/failed QC returns nonzero. Changed scientific protocols require
a new versioned `--output-dir`, still sharing the same ledger/remaining cap.

## Throughput and Safe Resume

The throughput launcher is a process-local operational adapter. The frozen
scientific config and original code still say four workers and are **not edited**.
The launcher forwards 16 workers to the original unit runner and shares only
provider input-token counts between identical payload/settings hashes. Its
in-memory cache coalesces concurrent misses, copies returned values defensively,
does not retain failed counts, and evicts completed entries at its 8,192-entry
target. It never caches generation/classification responses: independent samples
still dispatch separate model requests under their original logical IDs.

Original 4-request/second admission pacing, model/prompt/sampling settings,
unit/slot IDs, request payloads, retry limits, provider usage checks, transactional
reservations, $50 total cap, and QC remain unchanged. More workers do not authorize
more samples or a higher budget. No batching of multiple scientific trials into
one model prompt is introduced. Request order/timing can differ; this is not a
claim of paired random draws from an unseeded hosted model.

Each invocation appends `runtime_sessions/<unique-id>.started.json` and a separate
finished record, with worker/rate settings, launcher SHA, original protocol hashes,
stop/exit status and count-cache statistics. Those records are operational
provenance, not a replacement scientific protocol. The original modules are
unchanged on disk; context-scoped forwarding is restored when this process exits.
The launcher verifies existing protocols exactly, keeps the **same** output
directory and ledger, checks active stage locks, and does not bypass unresolved
provider liabilities. The old command still runs at four workers.

To switch a currently running original command:

1. Press **Ctrl+C once** and wait until it returns to the shell. The existing
   executor waits for submitted worker calls; do not repeatedly interrupt, close
   the terminal, send SIGKILL, or start another collection while it drains.
2. The old command may show a KeyboardInterrupt traceback. Complete unit rows
   remain saved. Paid receipts from workers that finished during shutdown also
   remain in the ledger, even if their unit rows were not yet inserted.
3. Once the process has exited, optionally check offline readiness:

```bash
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

Resume with the throughput production command above, using the same credential
file. It skips saved complete units and locally replays any completed paid receipt
whose unit row is missing. It does **not** restart the experiment, reset spending,
or charge a second time for those logical calls. Never create a new output/ledger
merely to get around a resume failure.

For future stops, the throughput launcher handles SIGINT/SIGTERM cooperatively:
stop admitting units, drain submitted work, retain paid receipts, leave the stage
incomplete, then return status130. It does not pretend a truncated unit stream is
a complete experiment. A partial unit-table tail replays safely at the next start.
Uncertain/sent provider liabilities after a crash or network timeout still block
resume; this adapter does not erase them or retry possibly charged requests.

Read-only timing audit at implementation: 4,067/42,000 generation units complete;
recent250receipts spanned150provider-creationseconds (~1.66responses/s), with
1.87smeanserverprocessing and no failures in that sample. Those250calls contained
only14distinct token-count payloads. At that speed generation alone had ~6.35h
remaining; sustaining4responses/s would imply~2.63h, **not a guaranteed timing**
and excluding later classification/QC. No paid speed benchmark or restart was
performed by the implementation agent; the user's existing process was left alone.

### Authorized Timeout Replacement

On 2026-11-23 a single generation request timed out after the throughput run had
saved15,227unitrows. The ledger also retained15valid completed paidresponses not
yet inserted into that table; they replay for free. The failed request had no
responseID or usage, so its possible charge cannot be proven zero. The user
explicitly approved retaining its **entire $0.00042175 reservation** and collecting
one separately labeled replacement. This does not increase the $50 total cap.

`luna_timeout_recovery` implements that specific exception without modifying the
frozen scientific code/configs or deleting financial evidence. It verifies an
eligible generation `attempt0` timeout, exact saved receipt, matching output
scope/protocol, idle stage locks, and absence of other unresolved/fatal calls.
It backs up the ledger, then in an exclusive transaction changes **only** the
original job's state from `unknown` to `abandoned_reserved` and appends an
authorization event. Its request/response, bound and null cost remain intact.
Every reservation sum still includes the original full bound. All other job
rows, prior costs and cap are checked unchanged. The old HALT is archived only
after those checks, not blindly deleted. Failed transactions roll back.

The updated throughput launcher routes this authorized unit to its existing
remaining `attempt1` slot. It validates the replacement's entire API payload
against the original timeout payload before dispatch. It does not resend the
original ID. Both original/replacement IDs and the retained liability are recorded
in `timeout_recoveries` and the authorization sidecar. Successful unit metadata
also carries `timeout_replacement_of_request_id`, `replacement_request_id` and
`original_charge_status`. This is a replacement sample, not a recovered original
answer. If the old call completed remotely, both may have been charged; the
original worst-case amount remains reserved to cover that possibility.

An invalid replacement replays the same receipt in the bounded retry loop rather
than buying an `attempt2`. If the replacement itself times out, collection stops
again; this authorization does not permit a third attempt or release either
liability. Other unknown calls and unrelated safety failures are never cleared.
The source-only matrix still requires all42,000valid unit responses; no missing
response becomes a zero or invented feature list.

Recovery preparation is local and makes **no provider calls**. Once explicitly
authorized, its reproducible command is:

```bash
.venv/bin/python -m leuven_expansion.luna_timeout_recovery \
  --request-id d11418d92e727711489678f01e83226524ddb57fbb3cf739f7afdb72384d7190 \
  --authorize-replacement
```

The command is idempotent for the same authorization. Do not use it to clear a
different unknown call without a corresponding decision. After recovery, use
the updated **throughput** preflight/run commands above, not the legacy runner;
the legacy code deliberately cannot dispatch an `abandoned_reserved` call.
No production restart or paid replacement is implicitly launched by recovery.

### Automatic Recovery Across Stages

The investigator subsequently approved **"Apply bounded recovery automatically
across stages"** after a first-attempt classification timeout. Generation was
already complete at42,000responses; classification had4,923savedbatches. This
supersedes the need to request approval separately for each eligible timeout,
not the $50 cap or the rule against a third attempt.

An immutable, scope-specific policy under the shared ledger's
`timeout_recovery_policies/` records the approval, ledger/output scope, all four
stages (`resolve`, `generate`, `classify_initial`, `adjudicate`), TimeoutError-only
eligibility, firstattempt0, replacementattempt1, full-reservation retention and a
32-run-attempt safety limit per launcher invocation. The original prompts,
scientific config, classifications and training settings are not changed.

Enable the policy and prepare recovery of existing eligible holds **offline**:

```bash
.venv/bin/python -m leuven_expansion.luna_automatic_recovery \
  --enable-automatic --recover-pending
```

This makes no provider calls. The updated throughput launcher reads this policy
automatically. Before collection and after an eligible timeout halt, it waits for
submitted requests to drain, checks every blocking ledger row, quarantines the
possible charges with their entire reservations, clears its in-process routing
cache, and resumes the same original pipeline/checkpoints. The old worker's halt
diagnostic may still print first; an `automatic_timeout_recoveries` message then
records the approved continuation. There is no need to stop a process merely
because that diagnostic appeared if it is proceeding with automatic recovery.

Simultaneous eligible timeouts share **one ledger backup and one transaction**.
Any failed validation rolls back the whole batch; unrelated rows and all charges
remain untouched. Authorization sidecars and the original halt are archived.
An interruption after commit but before archival can finish locally only when
the exact post-transaction ledger hash and approved policy still match. No new
model call is made to repair that local bookkeeping step.

Every affected unit gets at most one identical-payload replacement. Existing
paid complete receipts replay without charging again. Both possible charges are
covered by the ledger if the original timed-out call completed remotely. Unknown
second-attempt calls, calls still marked sent, non-timeout failures, identity or
usage violations, unrelated fatal receipts, source mismatches and budget exhaustion
still stop. The policy does not treat failures as negative features, invent task
labels, release uncertain charges or authorize unlimited retries.

After offline preflight passes, the production command is unchanged:

```bash
.venv/bin/python -m leuven_expansion.luna_throughput \
  --stage run --workers 16 --live \
  --env-file /path/to/abstract-task-feature-space/.env
```

The original single-generation recovery module remains unchanged for provenance
and its older authorization records. New all-stage/batch recovery lives in
`luna_automatic_recovery.py`; runtime sessions record its source/policy hashes,
each recovered request ID and the number of pipeline attempts.

### Exhausted Classification Batches

On 2026-11-24 the investigator approved **"Allow bounded single-feature fallback"**
after two classification batches exhausted their two ordinary attempts. One had
duplicate feature IDs followed by a timeout; the other returned duplicate IDs
twice. The invalid rows were not remapped by position or explanation. Fifteen
other simultaneous first-attempt timeouts remained recoverable under the earlier
policy; the exhausted second-attempt call had correctly blocked the whole group.

The immutable classification fallback policy permits only exhausted multi-feature
classification/adjudication batches, not regeneration or changes to successful
labels. Both ordinary receipts must exist and be unusable; a valid prior batch
is replayed instead. The new runtime calls the **same classifier/adjudicator**
once per feature, with unchanged feature text, taxonomy, model and token envelope.
Its one-feature schema admits only that feature's ID. This changes batch context,
so authorization/result sidecars and batch result provenance explicitly mark
`singleton_fallback` and `batch_context_changed`. It is not described as an
identical-batch retry or human-validated annotation.

Each singleton uses a deterministic `singleton:<stage>:<batch>:<feature>:once`
request namespace. There is at most **one paid call per feature**, including
across restarts and bounded wrapper retries. Partial successes replay from saved
receipts. A singleton timeout or invalid singleton cannot trigger another paid
singleton automatically. Labels/uncertainty are preserved from validated model
responses; no missing judgment becomes a zero or an inferred label.

For a second-attempt timeout, the whole possible charge stays reserved and the
financial event is recorded in `singleton_timeout_holds`, not in an alias that
could dispatch a third batch call. Mixed first-attempt/singleton-fallback timeout
groups share the existing atomic backup/transaction. All original paid responses,
bad-ID evidence, bounds and spending remain intact. No cap increase is authorized.

The agent enabled this policy and prepared the current holds locally without
issuing model calls. Reproduction (offline, idempotent approval/setup):

```bash
.venv/bin/python -m leuven_expansion.luna_classification_fallback --enable
.venv/bin/python -m leuven_expansion.luna_automatic_recovery --recover-pending
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

The same throughput production command resumes. Existing complete generation and
classification units are skipped. Newly exhausted classification batches trigger
the approved singleton fallback within the current stage, without requiring a
separate manual restart. Unknown singleton calls and unrelated errors still stop
safely. The current two exhausted batches require at most16newsingletoncalls;
their results are not yet present merely because bookkeeping/preflight succeeded.

Optional status, offline V2 audit, and training after complete automatic QC:

```bash
python -m leuven_expansion.luna_automated --stage status
python -m leuven_expansion.luna_automated --stage audit-v2
python -m leuven_expansion.luna_automated --stage train
```

Training requires no review file and makes no API calls. No training is implicitly
started by `prepare`, `preflight`, `run` or `qc`.

## Local Storage and Receipt Recovery (2026-11-24)

The collection suffered a local SQLite write failure after a provider response
had already been saved. This is not a timeout: resending it would risk paying
again unnecessarily. Runtime version 5 first checks saved receipts for `sent`
jobs, verifies the exact logical request, returned model, raw text, token usage,
reserved envelope and independently recomputed cost, and settles known usage
offline. It backs up the ledger and appends `receipt_reconciliations` records in
the same transaction as settlement. Invalid classification content stays invalid;
settlement is not approval of its task labels. Missing or mismatched evidence
still blocks. Unknown timeouts retain their existing full reservations.

Active output and budget directories now live outside Box sync, under:

```text
~/Library/Application Support/ISC-CI_Luna/isc_stage1_luna_automated_20261123_v2/
```

The old two `artifacts/` paths are directory symlinks to those same files. The
ledger is renamed, not initialized or forked; all jobs, cap amendments, unknown
liabilities and receipts remain. Immutable recovery policy files retain their
original logical ledger identity. Scientific configs, prompts, stage signatures,
output basename and request IDs do not change. A migration record is saved at
`artifacts/luna_local_storage_migration.json`. A prepared/interrupted migration
can be completed by rerunning the migration command; do not initialize another
ledger if a link or destination is missing. These absolute links are local to
this Mac, not portable cloud backups.

Offline checks and normal resume (use the real existing credentials path):

```bash
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
.venv/bin/python -m leuven_expansion.luna_throughput \
  --stage run --workers 16 --live --env-file /path/to/existing/.env
```

Preflight may reconcile already-paid saved receipts but sends no API calls.
The remaining invalid batch answer will replay without charge, fail ordinary
label validation and follow the previously approved bounded retry/fallback rules.
The storage fix does not expand those rules or increase the $50 total cap.

On return from a production run (including a drained interrupt or safety stop),
the wrapper attempts a locked, immutable `.tar.gz` snapshot in
`artifacts/luna_snapshots/`, with a SHA-256 manifest. If Box snapshot writing
fails, authoritative local data are retained and the failure is reported; no
requests are resent. Never resume a snapshot ledger concurrently with the live
ledger. A separate offline snapshot can be requested after stopping collection:

```bash
.venv/bin/python -m leuven_expansion.luna_local_storage --stage snapshot
```

For migration on this Mac, with collection stopped:

```bash
.venv/bin/python -m leuven_expansion.luna_local_storage --stage migrate
```

Only same-filesystem relocation is supported; a cross-device rename fails rather
than silently producing a second live ledger. Sync interference is a plausible,
not proven, cause of the original I/O error. Storage isolation reduces that risk
but does not promise that provider errors or accounting safety stops cannot recur.

## Bounded HTTP 520 Recovery (2026-11-24)

The Wi-Fi interruption produced 16 first-attempt timeouts, which were recovered
on the next launch under the existing timeout policy. A later, separate request
returned **HTTP 520**, without a model response or token usage. The timeout-only
handler correctly refused that different failure; repeatedly launching the same
command could not clear it. The HTTP response alone cannot establish whether
the provider performed or charged for the request.

The investigator explicitly approved **"Allow bounded HTTP 520 recovery"**.
Runtime v6 supports that approval through a separate immutable
`http520_recovery_policies/` record, without rewriting the timeout approval.
It allows only first-attempt HTTP 520 failures with exact matching receipt and
request, no model response/text/usage, no known cost or quota rejection, the
approved run/model, and an appropriate dispatch-uncertainty halt. The whole
original reservation stays charged against the same $50 cap as
`abandoned_reserved`. Only the existing attempt1 slot may be used, with the exact
same payload; no third batch attempt or new singleton authorization is added.

Offline, idempotent policy setup and pending-hold preparation:

```bash
.venv/bin/python -m leuven_expansion.luna_automatic_recovery \
  --enable-http520 --recover-pending
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

The agent performed this setup for the current run. Production still requires
the usual explicit resume command:

```bash
.venv/bin/python -m leuven_expansion.luna_throughput \
  --stage run --workers 16 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

Recovery uses the existing locked backup/transaction and route journal. The
legacy `timeout_recoveries` table/list and `timeout_replacement_of_request_id`
metadata names remain for compatibility, but new events explicitly identify
`recovery_kind=unknown_http520`, `http_status=520`, and the separate gateway
authorization/hash; replacement metadata names the origin error/status too.
That approval is verified before route replay and interrupted-HALT cleanup.
Provider receipts and possible charges are never relabeled as successful
answers or free requests. Other HTTP statuses, known usage, identity mismatches,
unrelated halts and a second-attempt HTTP 520 remain blocked.

## Local Ledger Writer (2026-11-24)

The resumed run reached 17,777/17,778 initial classification batches. One batch
remained `error: disk I/O error`, with a `reserved` attempt0 and no saved response.
There are 142,214 validated preliminary labels; eight initial labels are missing.
The frozen final QC's `present:0` means the **final** task-label CSV is absent,
not that preliminary labels disappeared. Its matrix-inventory check requires
final task coverage, so all twelve matrices receive that warning while the final
label table is absent. Its `generation.complete` also includes finalized-stage
provenance errors. These coupled report fields do not override the 42,000 saved
valid generation responses or authorize training from incomplete task targets.

SQLite reports the existing databases' actual paths in local Application Support
and both pass `quick_check`; storage isolation alone did NOT eliminate I/O errors.
The underlying OS/SQLite error remains unproven. Runtime v7 adds an operational
ledger adapter (`luna_sqlite_runtime.py`), leaving frozen scientific code unchanged:

- One process-local, serialized connection per canonical local ledger, WAL mode,
  `synchronous=FULL`, and the existing transactional cap/at-most-once dispatch.
  The writer lock is never held over an HTTP request. Other processes remain
  constrained by SQLite transactions and the same controller/stage locks.
- At most three local attempts for IOERR/BUSY/LOCKED. A reserve or settlement
  commit error is checked against the exact durable request/cost/response before
  repeating a database operation. A dispatch-state error can retry only if the
  durable state is still `reserved`. If it is `sent` or cannot be established,
  dispatch remains blocked; no new API replacement is authorized by this layer.
- Read-only/corrupt database errors are not retried as transient. Persistent
  failures preserve reservations and stop. Runtime-session records retain the
  operation, SQLite numeric/extended error name, message and canonical path.
- Standalone backup databases are explicitly closed and normalized to DELETE
  journal mode, avoiding WAL sidecar dependencies. Box archive creation first
  checkpoints the local WAL and refuses a busy checkpoint. Existing scientific
  stage databases are not switched to WAL or otherwise rewritten by the adapter.

This reduces connection/journal churn and adds bounded recovery and diagnostics;
it does not establish the original error's cause or promise future errors cannot
occur. The existing reservation for the last initial batch is reused on resume,
not released or replaced under a new ID. No labels or successful responses were
invented to fill the gap. Resume with the same production command above.

## Separate V2 Audit

The automatic audit inspected all seven original data files: CSV schemas, 6,021
numeric `.ex` rows and the hash-pinned pickle's 36 numeric arrays. All 2,541 IDs
and task assignments exist, but **zero explicit descriptions** were recovered.
There is no text dictionary in the pickle. The scanner detects explicit numeric
ID/text CSV mappings and conflicts when available; it does not substitute the
1,995 downstream descriptions by position or invent names using a model. Full
V2 remains disabled regardless of available budget. No V2 judgments were sent.

## Verification

RED tests caught missing modules, an undetected incorrect matrix export and an
adjudicated assignment retaining its old explanation. GREEN independently checks
raw-to-matrix values and preserves both explanations with the selected label.
Tests cover original IDs/names, automatic fallback, six prompts, bounded retries,
replay, uncertainty, missing data, auxiliary targets and original trainer imports.
Final counts/reproduction commands are recorded in `SCRATCHPAD.md`.

## Full-Domain Stage 1 Comparison Figures

The reporting-only adapter is
`ISC-CI_LLM_validation/plot_luna_stage1_comparisons.py`. It reads the completed
28-model full-domain cohort (four corrected human seeds, four seeds for each of
the six Luna conditions) and the preserved ten-seed released/literal ISC
references. It does not train, collect judgments, change task labels, or touch
the spending ledger. Do not use the old reduced-293 reporting entrypoints for
this cohort.

Install the plotting-only requirements alongside the pinned training environment:

```bash
.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-figures.txt
.venv/bin/python ISC-CI_LLM_validation/plot_luna_stage1_comparisons.py \
  --run-dir artifacts/isc_stage1_luna_automated_20261123_v2 \
  --output-dir ISC-CI_LLM_validation/reports/luna_stage1_comparison_20261124_v2
```

Use a new versioned output directory to regenerate an existing completed report;
the script refuses to overwrite an existing directory. A run produces four
figures in PNG/PDF/SVG, item predictions, raw and hub RDMs, seed-level/summary
tables, an interpretation, and a hashed input/output manifest. Hub intervals
resample seeds; the original 234 human-triplet intervals resample items and
seeds. All four existing stimulus-mapping variants are reported separately.

The original ISC triplet name crosswalk is reconstructed, not recovered author
metadata. Read `RESULTS.md` before treating these figures as an exact behavioral
replication. No new full-domain ISC-CI behavioral simulations are implied by the
Stage 1 figures. Full-domain V2 is unavailable and V4 remains deferred.
