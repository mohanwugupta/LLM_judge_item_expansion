# Luna V4 Source-Only Judging: V3.1 A/B/C

## Scope

Authorized 2026-12-02: judge every existing generated object-feature assignment
in full Luna V3.1 A/B/C, without feature subsampling. Three independent V2
first-pass prompt variants use Luna; they are not three different model families.
The unchanged V2 adjudication procedure adds three calls when triggered.
No full object-feature cross-product completion or model training is authorized
by this collector.

| Condition | Original objects | Features | Generated source assignments |
| --- | ---: | ---: | ---: |
| V3.1-A | 350 | 35,177 | 37,980 |
| V3.1-B | 350 | 15,145 | 20,993 |
| V3.1-C | 350 | 31,168 | 35,019 |

The union contains 84,643 unique pairs. Identical pairs share exactly one
three-prompt panel and its adjudication across conditions; this avoids 9,349
duplicate panels. Condition membership is recorded explicitly. Consequently,
conditions are not statistically independent replications of shared judgments.
No condition or human outcome appears in the judging prompt. Original IDs,
names, feature descriptions and existing metadata-disambiguated generation
targets are preserved. Feature IDs sent to the old integer-ID contract map
deterministically back to the original hash IDs.

## Budget and Safety

User clarified **$60 additional for this run**, not $60 project total. Before
collection, existing settled charges were $27.764449375 and held uncertain
liabilities $0.050640375. The shared total ceiling is therefore **$87.81508975**.
Every old charge and reservation remains in the SAME ledger. The audited
amendment records identical before/after job hashes and a standalone backup.
No prior reserve was released or silently treated as uncharged.

The transactional controller reserves the input bound and full output envelope
before every paid dispatch. Unknown charges remain reserved. Identity/usage
failures halt admission, and paid receipts are replayed on resume without new
charges. An up-to-24-cell deterministic condition-stratified smoke supplies observed
costs. A smoke extrapolation over $60 blocks automatic full production. Even
when the forecast fits, it is not a guarantee; the ledger remains the hard cap.
Incomplete data never passes finalization.

The old collection configuration remains frozen at its historical $50 cap;
do not use the old generation entry point to resume this new experiment.
Only the new source-judging entry point uses the appended allowance.

## Locations

Versioned scientific output:

`artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/`

Includes the frozen config, protocol, source hashes, exact source units, test
evidence, budget audit, preflight, smoke forecast and production status. Live
SQLite databases and paid receipts live alongside the existing local Luna
ledger outside Box, avoiding the previously diagnosed cloud-storage I/O problem.
The source list is not a newly generated or judged feature inventory.

When complete, `finalized/` contains source resolutions and full-width ordinal,
locked (`>0`) and previously calibrated source-pruned matrices. Calibration is
reused from the existing frozen threshold file, not refitted to current human
behavior or new judgments. No positive-support feature-retention rule is silently
applied: full inventories and all 350 objects remain available for later decisions.

Ungenerated ordinal cells are **NaN (unjudged)**. Binary source-pruned matrices
use implicit generation-membership zeros; these must NOT be described as
verified negative applicability judgments. Provisional adjudications retain
`needs_human_audit` provenance but do not require human annotation to continue.
Task classifications remain the existing automated labels, not human-validated.

## Commands

```bash
.venv/bin/python -m leuven_expansion.luna_source_judging --stage prepare
.venv/bin/python -m leuven_expansion.luna_source_judging --stage preflight
.venv/bin/python -m leuven_expansion.luna_source_judging --stage amend-budget
.venv/bin/python -m leuven_expansion.luna_source_judging \
  --stage smoke --workers 8 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
.venv/bin/python -m leuven_expansion.luna_source_judging \
  --stage run --workers 16 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

Run only one collector. The runtime lock rejects a second one. The full command
automatically finalizes only after every source pair has a valid saved result.
Repeating a command reuses saved responses, including smoke responses, rather
than dispatching identical paid calls again. A safety halt is not permission to
clear an uncertain reservation or repeat a remotely ambiguous request.

## Tests

TDD RED: missing source-judging module. GREEN: source-union/deduplication,
identity mapping, missing-data exclusion, unchanged three-plus-conditional-three
judge calls, safety-halt propagation, budget preservation, hash compatibility,
and standalone WAL-backup regression. Combined existing/new suite:

```bash
.venv/bin/python -m pytest -q \
  tests/test_luna_source_judging.py tests/test_luna_budget_amendment.py \
  tests/test_luna_collection.py tests/test_luna_sqlite_runtime.py
```

39 passed in 4.13s. No ISC training architecture, labels, scientific prompt,
adjudication rule or prior result file was changed.

The v1 smoke is preserved: 21/23 cells completed, and two failed exact target-word
echo validation when outputs omitted parenthetical source categories. It spent
$0.015262625 including all first-pass/adjudication calls. No failed response was
coerced into a score. V2 adds singleton target-word/feature-ID enums to the already
strict response schema; scores, prompts and adjudication rules remain unchanged.
It repeats the small smoke under a fresh paid-request identity, accounting for
both attempts under the SAME additional $60 allowance. The allowance was not reset.

## Launch Record

V2 smoke completed 23/23 cells with zero failed units, 111 calls, cost
$0.015378125. Observed adjudication fraction was 60.87%; mean input/output tokens
624.41/120.98. The tiny-smoke full-run extrapolation is $56.59, not a guarantee.
Both smoke versions together accounted $0.03064075 before full production.

Full production was launched locally on 2026-12-02. See `production_launch.json`
for PID, exact command and timestamp; `production.log` for progress. This is a
long-running background process, **not a completed dataset**. Keep the computer
awake and connected. No further scientific experiment or training starts when
collection ends. At-budget, safety-failed or incomplete output is never silently
promoted to a complete matrix.

## Network-Interruption Resume

The first production attempt stopped after 3,548 completed pairs, with six
`RemoteDisconnected` and five `TimeoutError` calls lacking a provider response
or usage. Their total upper reservation is $0.005054125. The user requested
resuming from saved progress. `luna_source_recovery` supports one separately
labeled replacement per original uncertain call, retaining every possible
original charge and the same total cap. Both calls could have been charged.

Recovery backs up the shared ledger, verifies exact original receipts/payloads,
changes only eligible `unknown` flags to `abandoned_reserved`, records routes in
`source_network_recoveries`, and archives only the matching safety halt. It
cannot clear unrelated errors, change a payload, release a reservation, or create
a third attempt after a failed replacement. Successful calls at other slots are
replayed under their original identities, not rerun. Frozen source-unit signatures
and the existing production SQLite database remain unchanged.

After an interruption, use the recovery entry point instead of the original
collector command:

```bash
.venv/bin/python -m leuven_expansion.luna_source_recovery \
  --stage run --workers 16 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

No manual annotation is involved. If the error is ineligible, the safety halt
remains and no paid call is sent. Restarting is not authorization to discard
unknown charges or increase the budget. Regression tests including slot routing,
payload parity, retained liabilities and no-third-attempt checks: 44 passed in
2.67s. Recovery policy/implementation are separate from the frozen scientific
collector; no scientific prompt, label or scoring change is required.

Restart verified: completed source-pair count advanced from 3,548 to 3,592;
the shared HALT is absent, and requests are active. Current process metadata is
in `production_resume_20261202.json`; the original `production_launch.json` is
historical and deliberately preserved. This is not a completion statement.

On the later explicit restart request (33,340 completed pairs), the halt reason
was a pre-dispatch token-count failure alongside eight uncertain disconnections.
Recovery now permits this specific combined case only after a successful exact
provider token-count recheck within the existing input ceiling. Failed or missing
count proof leaves the halt and all liabilities intact. Unknown paid calls still
require matching receipts and the same one-replacement-per-call limits. No price,
cap, prompt or scientific configuration is changed. Regression: 45 passed in 8.79s.

For the subsequent nine `URLError` failures, the same bounded replacement policy
requires a successful exact provider-count/connectivity recheck before clearing
the halt. All original reservations remain held; no HTTP response or usage may
be present, and unrelated error classes still block recovery. Regression coverage:
46 passed in 3.36s. The restart uses process-scoped `caffeinate -i` to prevent
idle sleep only while collection runs; manual sleep/lid closure and network or
provider failures can still interrupt it. No persistent system setting changes.

## Automatic Supervision

The current entry point is `leuven_expansion.luna_source_supervisor`. Do not
launch the older manual collector/recovery commands while its supervisor is
active. `supervisor_status.json` distinguishes `running`, `backoff`,
`checking_recovery`, `complete` and terminal `stopped`; the underlying HALT can
temporarily exist while the supervisor is safely reconciling it. Read
`supervisor_events.jsonl` and `production.log` together for operational history.

```bash
/usr/bin/caffeinate -i .venv/bin/python -u \
  -m leuven_expansion.luna_source_supervisor --workers 16 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

The supervisor retries free input-token counting up to three times with 2/4s
delays before any paid dispatch. Eligible paid transport failures are quarantined
using the existing receipt/payload/full-reservation checks, then resumed after
30/60/120/240/300s backoff. Transient HTTP statuses are limited to 500, 502, 503, 504
and 520 and require fresh provider-health proof. Each uncertain paid call still
has only ONE labeled replacement; replacement failures cannot trigger a third
attempt. All old and new possible charges count against the same $60 allowance.

Pure pre-dispatch count failures without unknown paid calls can recover only
after exact provider revalidation; no ledger rows are modified. A fresh health
client is used for each recovery so cached counts cannot masquerade as present
connectivity. Other completed calls/units are replayed from saved data.

Automatic recovery is bounded to 20 restarts per supervisor invocation and stops
after five consecutive interruptions without item progress. Authentication,
identity/accounting inconsistencies, invalid scientific results, exhausted
replacement slots, budget exhaustion, and unrecognized halts remain terminal.
No scores are manufactured and incomplete units cannot pass finalization.
The supervisor never retrains models or changes prompts, model settings,
classification labels, thresholds, source units or training procedure.

TDD: supervisor tests initially failed on its missing module. New regression
tests cover transient recovery/backoff, persistent outages, restart limits,
authentication errors, unchanged reserves/caps, restricted gateway statuses,
pure counting recovery and refusal to auto-retry invalid scientific responses.
Combined relevant suite: 57 passed in 3.56s. Frozen scientific sources remain
unchanged; current operational policy is recorded in `supervisor_policy_v2.json`.
The original `supervisor_policy.json` is preserved as historical policy v1.

Policy v2 adds HTTP 500 after the first supervised attempt stopped at 36,439
pairs on one response-free HTTP 500 request. The call had not used a replacement;
the old generic error message did not mean an actual third attempt was needed.
The new case failed its regression test before the whitelist correction, then
passed. Combined regression: 58 passed in 4.48s. One-replacement, receipt/payload,
provider-health and budget checks remain unchanged. No paid allowance was reset.
