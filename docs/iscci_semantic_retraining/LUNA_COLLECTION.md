# Luna API Feature Collection

**Historical v1:** Current automated production commands and the authorized
**$50 total** cap are in [LUNA_AUTOMATED.md](LUNA_AUTOMATED.md). The $25 settings
and review gates below describe the preserved v1 smoke, not current production.
Do not use the v1 CLI to launch new collections after the budget amendment.

Date: 2026-11-23. This is a separate hosted-model condition, not a Qwen replacement
inside existing artifacts and not model training. The user authorized **$25 total**
for this project's Luna calls, including smoke tests, invalid-response retries and
production. Other projects' credits or budget authorizations are not imported.

## Infrastructure Port

Reusable code was adapted from the user's `abstract-task-feature-space` project:
Responses payload construction, uncached hosted HTTP transport, provider token
counting, literal environment-variable loading, and transactional at-most-once
budget reservations. Source filenames, commit and hashes are in
`leuven_expansion/hosted_support/PORT_PROVENANCE.json`. There is no runtime import
from that directory, no copied `.env`, and no dependency on its experiment logic.

The original repository is left unchanged. Existing Qwen scripts/settings and
scientific results remain unchanged. Original feature prompts, validators,
V2 panel/resolver, canonical object/task templates and collection primitives are
reused from this repository. The new API entry point is:

```bash
python -m leuven_expansion.luna_collection --help
```

## Frozen Hosted Condition

- Model: `gpt-6-luna`, Responses API, strict structured JSON, reasoning effort low.
- Only the exact requested model is accepted; no fallback model or endpoint.
- Provider metadata and every paid response retain requested/returned IDs,
  response IDs, available fingerprints, raw bodies, token counts and usage.
- The available identifier is an alias, not a verified immutable weight snapshot.
  A successful Models GET does not establish task quality or stable model weights.
- Temperature and seed are **not sent**. Original seeds remain bookkeeping IDs
  only; paired Qwen random-number parity is not claimed.
- Generation and judging have a 700-output-token envelope; classification 2048.
  These include reasoning tokens. The hosted envelope is an explicit deviation
  from Qwen's envelope, not an undisclosed prompt change.
- V3 and V3.1 A/B/C remain six separate conditions, with 20 independent calls per
  original object/prompt. No previous responses are silently reused.
- The separate 33-class collection taxonomy remains a reconstruction, not a
  verified original numeric task dictionary. Human review/consolidation remains
  necessary before training.

Capability/pricing were checked against the
[official model documentation](https://developers.openai.com/api/docs/models/gpt-6-luna)
on 2026-11-23. Standard input/output rates are $0.10/$0.50 per million tokens;
cached input is $0.01 and basic cache writes $0.125. Requests specify the default
service tier, no tools, no regional endpoint and `store=false`.

For safety, accounting uses **$0.125 per million for all input tokens**, ignoring
cache discounts, and $0.50 for output. Thus `settled` is a conservative accounted
upper cost, not an independently reconciled provider invoice. Reasoning is part
of output usage and is never added a second time. The cap guarantee assumes the
frozen pricing/envelopes; provider overages or unexpected service tiers halt
collection and retain the evidence rather than hiding excess usage.

## Budget and Recovery

All runs/versions in this checkout share:
`artifacts/isc_stage1_luna_budget/accounting.sqlite3`.
The $25 ceiling is fixed on first initialization and cannot silently reset on
resume. Every request first obtains a provider input-token count plus framing
reserve; its maximum input/output cost is reserved transactionally before dispatch.
Known usage settles conservatively; unknown usage retains the full reservation.

Transport has no SDK retries or response cache. Successful receipt replay happens
only for the same logical call. Independent participant replicates and identical
adjudicator prompts have different logical slots and remain distinct paid calls.
Smoke has a different logical namespace from production and cannot populate it.
Known invalid structured responses permit at most two unit attempts, with every
attempt preserved and accounted. A timeout/unknown outcome is **never** retried
automatically, including through the original judge's retry handler. Quota/model/
identity/accounting failures stop collection. Rate-limit rejections are retained
as known-not-executed responses with bounded retry behavior.

Use one shared checkout/ledger host. Independent copies of the ledger on two
machines cannot enforce a shared cap; do not launch parallel paid runs from
separate checkouts. Do not delete, regenerate or increase the budget ledger to
get around a stop. Export archives alone are data transfers, not authorization
to resume paid calls with a new empty ledger.

Local recovery after a saved-receipt/ledger-write interruption makes no API call:

```bash
python -m leuven_expansion.luna_collection --stage reconcile
```

Unresolved sent/unknown liabilities or `HALT.json` require explicit investigation
and provider-receipt reconciliation. Do not manually clear them merely to retry.

## Dataset and Cost Gates

The API does not repair missing scientific inputs:

- Original scope remains **350 objects**, not 293. The same 26 ambiguous names
  require identity/display-name evidence before production.
- V2 still needs a verified dictionary for all **2541 original feature IDs**.
  The old 1995 text features are not a substitute; missing cells are not negatives.
- Full V2 additionally cannot be funded under the current cap: its configured
  first-pass *maximum-output envelope alone* is $933.8175, before input or any
  adjudication/retry. This is not an estimate of actual expenditure; it shows why
  a bounded full completion cannot be promised for $25. Keep full V2 on the
  cluster or obtain a separately authorized budget/protocol. Smoke V2 cells work.
- V3/V3.1's configured generation output envelope is $14.70 for 42000 responses,
  before input, retries and downstream classification. The $25 cap can stop an
  unfinished collection; it is not a promise that every stage fits.

Preflight and budget stops never emit a purported complete feature matrix from
partial judgments. Partial data remain clearly incomplete and exportable for audit.

## Commands

Settings: `configs/stage1_luna_collection.json`.
Output: `artifacts/isc_stage1_luna_collection_20261123_v1/`.
No GPU, vLLM server or cluster is required. Use an environment with numpy, pandas
and jsonschema; the hosted HTTP/accounting path uses the standard library.

Offline preparation/planning:

```bash
python -m leuven_expansion.luna_collection --stage prepare
python -m leuven_expansion.luna_collection --stage plan --task generate
python -m leuven_expansion.luna_collection --stage plan --task judge
```

Reviewed input manifests can be copied at preparation with `--input-dir` pointing
to a compatible Qwen collection directory; responses are never imported. Existing
edited Luna inputs are not overwritten. Changes after collection require a new
versioned output directory, while retaining the shared budget ledger.

Explicit live calls load only the named credential from the shell/project `.env`
or an explicit existing `.env` path. Values are literal, not shell-evaluated, and
are never logged or copied:

```bash
python -m leuven_expansion.luna_collection --stage identity --live \
  --env-file /path/to/abstract-task-feature-space/.env
python -m leuven_expansion.luna_collection --stage smoke --live \
  --env-file /path/to/abstract-task-feature-space/.env
```

Smoke collects three original objects under all six prompts, six synthetic V2
cells, and two synthetic task descriptions. It tests transport/schema/accounting,
not human behavior or label validity. See `smoke_result.json`, `smoke_preview.csv`,
raw `receipts/`, and `budget_report.json`. Production and paid network calls
never start from default `prepare`, `plan`, `status`, `finalize` or `export`.

Once scientific inputs are reviewed and smoke passes, generation can be invoked
explicitly. No such production run is authorized by a failed preflight:

```bash
python -m leuven_expansion.luna_collection --stage generate --live
python -m leuven_expansion.luna_collection --stage finalize --task generate
python -m leuven_expansion.luna_collection --stage classify --live
python -m leuven_expansion.luna_collection --stage finalize --task classify
```

The live commands can take `--env-file` as above. Status/accounting:

```bash
python -m leuven_expansion.luna_collection --stage status
```

Completed requests and already-received invalid attempts replay their receipts;
unresolved requests are not silently resent. Inputs/model/settings/code hashes
remain part of the immutable protocol.

## Feature-Space Outputs

Complete generation finalization exports participant responses, raw memberships,
an exact-phrase candidate catalog and six full-350-object count/source-only binary
matrices. No rater/object-frequency cutoff or embedding merge is applied. A source-
only zero means **not generated**, not a verified negative. Rare features remain.
Final semantic consolidation is still a separate reviewed step.

If a future approved full V2 run completes, its finalizer exports all original
350x2541 decisions and original feature/task metadata. V2 uses the existing
`final_feature_value > 0` conversion and preserves unresolved-audit flags.
Classification exports candidate IDs, labels and uncertainty without claiming
historical numeric correspondence. Every finalized stage remains
`training_authorized=false`.

Export/verify data after stopping paid jobs:

```bash
python -m leuven_expansion.luna_collection --stage export \
  --archive artifacts/isc_stage1_luna_collection_20261123_v1_export_01.tar.gz
python -m leuven_expansion.luna_collection --stage verify-export \
  --archive artifacts/isc_stage1_luna_collection_20261123_v1_export_01.tar.gz
```

Archives retain checksums and incomplete-stage disclosure. Credential files are
not allowed inside exportable artifacts. They do not include the shared ledger
outside the collection; preserve that ledger separately for accounting/recovery.

No automatic ISC/ISC-CI fitting, human evaluation, threshold tuning or Git push
occurs in this workflow.

## Executed Smoke

On 2026-11-23, exact `gpt-6-luna` availability was confirmed through the Models
endpoint, then the separately budgeted live smoke passed:18generationresponses,
6V2cells and2tasklabels across40paid calls (including a3-call adjudication panel).
Conservative accounted cost was$0.004283,remaining$24.995717,with0unsettled
reservations. A second invocation skipped all25completed units and made no new
paid calls; the ledger remained at40calls and the same amount.

The returned synthetic task labels were Outside part(6) for `has wings` and
Associated object(32) for `is cooked in a pot`. Sample V3.1-B outputs included
bee/wings-honey-sting, monkey/tail-climbing, and apple/crunchy-sweet-fruit.
These demonstrate operational collection, not measured human-likeness, taxonomy
validity or behavioral agreement. No production features or trained models were
created. Preserve raw receipts and the aliased-model caveat when interpreting them.
