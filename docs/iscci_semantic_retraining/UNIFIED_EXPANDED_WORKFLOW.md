# Unified and Expanded ISC / ISC-CI

## Current Status

Supplemental NOVA classification, fixed native training and evaluation are complete
under `artifacts/unified_expanded_20261208_v1` inside `ISC-CI_LLM_validation`.
All240 representation/membership evaluations and103paired comparisons completed.
The consolidated report and14figures are in the corresponding reports directory.
Completion does not establish behavioral equivalence; use paired uncertainty.

Authoritative PRD: [PRD_UNIFIED_EXPANDED.md](PRD_UNIFIED_EXPANDED.md).
Reference commit: `1626415f003c5756c11f295ecd3a319e8b61c9b8`.

The user approved category-aware automatic auxiliary labels and $20 additional
for this scope. All primary objects have numeric size/category labels. Confidence,
uncertainty and disagreement are separate provenance, not training categories.

## Data and Label Decisions

- Preserve the original 350-object, 2,541-semantic-feature human dataset,
  original task grouping, auxiliary targets, and approved full-target parser
  correction. Original target values, feature-task array and example order match
  exactly: fingerprint
  `ed14c0f27d00114198c3506111c269e074894749defe84a364b1155ec6ff00fc`.
- NOVA publishes 787 concepts and 8,202 columns; its paper reports 786 concepts.
  Preserve all published concept IDs. Audit, but do not train or pay to classify,
  the 331 globally empty columns. Full training uses 7,871 nonempty features.
- Preserve 6,993 previously classified NOVA features and four additional exact
  cached matches. Classify only the remaining 874 features.
- Preserve original auxiliary targets for 277 verified overlapping objects.
  Collect 510 additional object labels using source examples and each object's
  own feature profile. Never silently substitute an object.
- Original size supervision is `size_for_animal_instrument_dataset`, not a
  universal physical-size or dining-table threshold. Category-aware extension
  retains source conventions, including folk biological categories and source
  exceptions. It is not newly verified human ground truth.
- Every primary object receives size 0/1 and category 0/1/2. The separately
  labeled verified-only auxiliary sensitivity masks novel size/category
  supervision, not object identities, semantic targets, or classification records.
- Semantic classification has 4,037 uncertainty flags and 278 out-of-inventory
  flags; auxiliary records have 173 size and 54 category uncertainty flags.
  These are retained rather than hidden or used to select a favorable subset.
- The initial frozen config contains a historical `pending_scientific_scope_reply`
  field. The subsequent approved decision is recorded additively in
  `label_plan/auxiliary_decision.json`; the frozen original config was not rewritten.

## Paid Collection

Expected cost was $0.398; the conservative bound was $11.782, including batch
retries/adjudication and bounded singleton fallback. Actual conservative accounted
usage was **$0.3401455**, 347 completed requests, zero unresolved reservations.
This uses the existing pricing configuration, not a newly verified invoice rate.
No generation or applicability-completion calls were made.

The existing shared ledger was amended in place to $110.290212125, enough for
the prior accounted liabilities plus this additional $20 scope. All prior rows
and uncertain reservations were preserved. The amendment has equal before/after
job hashes and a standalone backup. Nothing was reset or released. The run has
an independent transactional $20 limit; $19.6598545 remains unused.

The provider rejected `uniqueItems` during free token counting, before any paid
auxiliary dispatch. `unified_collection_recovery.py` removes only that unsupported
transport-schema keyword. Original local validation still enforces uniqueness.
Original plans, prompts, successful receipts and their budget scope remain intact.

Live accounting and credentials remain outside the repository. Do not commit
`.env`, live SQLite databases, backups, or provider credentials.

## Registered Fits

The deduplicated registry was completed before new primary training:

| Stage | Required | Reused | New |
|---|---:|---:|---:|
| ISC40 encoders | 40 | 15 | 25 |
| ISC-CI400 context models | 240 | 16 | 224 |
| Original-task control adaptations | 120 | 24 | 96 |

Conditions include human350 and V6350; matched277 human, V5, V6, constrained
random and NOVA; full NOVA787; its matched-vocabulary encoder; and its verified-only
auxiliary sensitivity. Every primary family uses paired seeds 0,1,2,3.

Reused human350/V6350 encoders retain their exact native data lineage. Matched
seed0 human/V5/V6 encoders and all four completed NOVA277 encoders pass exact
target/object/feature/order/seed checks. Reused context models additionally pass
matrix, row/column order, settings, epoch, seed, and bitwise frozen-embedding checks.

Restricted/expanded conditions share encoders. Filtered means at least four
positive object rows; unfiltered means all nonempty semantic columns. Unified
human context targets use semantic presence, not invented rater counts.
Feature-locked expanded variants retain restricted feature IDs without silently
reapplying the expanded prevalence threshold. Original separate-norm replication
retains its historical rater cutoff. Auxiliary outputs never become contexts.

The new fixed random277 control keeps the V5 source matrix unchanged and swaps
V6 additions inside the frozen K10 candidate pool. Both277-domain margins and
228-domain feature margins are exact. It reached202,470 accepted swaps in388,190
proposals;32.39% of added edges changed. This is a finite constrained chain,
not proof of a uniform independent null. Four model seeds do not quantify
random-matrix uncertainty.

`experiment_registry.csv` records ISC output feature IDs including auxiliary
dimensions; the associated matrix files contain semantic dimensions only.

## Runtime and Resume

Largest-shape profile: ISC approximately8.06 seconds/epoch; ISC-CI approximately
0.58 seconds/epoch. The context timing used a shape-correct constant-embedding
proxy and discarded its weights. Estimated primary training8.3 hours at two
workers; conservative extrapolation16.7 hours. Control adaptations, I/O,
uncertainty analysis and figures are additional. This is not a completion guarantee.
Profile RSS peaked near2.67GB; estimated checkpoint storage18.05GB with507.9GB
free at preflight. Threads per fit1; workers2.

ISC saves native Adam/RNG snapshots at epochs5,10,20,30,40. New ISC-CI runs save
epochs100,200,300,400. Resume from exact saved optimizer/RNG state; do not copy
later checkpoints backward. Previously completed models are checked, not retrained.
The detached coordinator is wrapped in temporary `caffeinate -i`; closing the lid,
rebooting, power loss or explicit suspension can still interrupt it.

From the project root:

```sh
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_unified_expansion.py --stage preflight
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_unified_expansion.py --stage run --workers 2
```

Do not start a second coordinator while `pipeline_lock` is held. To inspect:

```sh
tail -n 10 ISC-CI_LLM_validation/artifacts/unified_expanded_20261208_v1/training.log
cat ISC-CI_LLM_validation/artifacts/unified_expanded_20261208_v1/pipeline_status.json
cat ISC-CI_LLM_validation/artifacts/unified_expanded_20261208_v1/status.json
```

## Evaluation and Outputs

Evaluation scopes were frozen before new predictions. Common-item comparisons use
the verified228-object intersection. Each model also has its own maximum-coverage
scope, with retained/excluded item counts, human distributions and missing identities.
No behavioral results select labels, features, thresholds, epochs or architectures.

The evaluator reuses original task loaders, scorer-parity checks, item predictions,
cross-validated measurement mappings and2,000 crossed item/seed bootstrap draws.
Original paper statistics, correlations, directional agreement and constant-choice
baselines remain separate. Qualitative simulations are not human observations.
Geometry uses within-model RDMs; hidden coordinates are never aligned or averaged
across independently initialized networks.

Original ISC control tasks retain native updates, output-noise settings, criterion
and safety cap. Missing original stimuli are explicitly excluded, not substituted.
The existing original human condition-level measures are reused, not a fabricated
item-matched human benchmark. A matched-human seed0 engineering run completed all
three control procedures before the main queue was launched.

The public NOVA matrix repository did not supply the reported1,424 selected human
triplets. No missing human responses are manufactured. Source-selection bias in
those proposed NOVA judgments remains documented.

Reports will appear in `ISC-CI_LLM_validation/reports/unified_expanded_20261208_v1`:

- `fit_counts_before_training.json`, `resource_forecast.json`, `label_quality.json`:
  already available.
- `statistics/summary.csv`, `statistics/paired_contrasts.csv`:
  common-item uncertainty and paired contrasts after training.
- `maximum_statistics/summary.csv`: separately scoped maximum-coverage results.
- `representations/`: raw, semantic, ISC triplet and context-dependent analyses.
- `controls/`: original control-learning recovery and human comparisons.
- `unified_summary_per_seed.csv` and
  `unified_summary_with_paired_item_seed_intervals.csv`: consolidated results.
- `constant_response_baselines.csv`, `rdm_behavior_associations.csv`.
- `figures/`, `figure_manifest.json`, `CONSOLIDATED_RESULTS.md`.

No automatic new architecture/exposure sweep or V7 collection is authorized.
Publication should include completed, verified results; a running queue is not
evidence of behavioral recovery. Preserve all previous scientific artifacts.

## December 9 Evaluation Recovery

All25 new ISC fits and224 new ISC-CI fits completed, as did all120 original-task
control adaptations (including reused runs). All40 behavioral control fits reached
the criterion; none hit the safety cap. The original reporting routine wrote its
tables/figures but stopped at its final manifest because `controls/protocol.json`
had not been created by the unified wrapper.

`semantic_retraining.unified_evaluation_recovery` validates all adaptation hashes,
every expected condition/seed/measure and original ANOVA output before recovering
that missing metadata. The protocol explicitly says it was reconstructed AFTER
execution from the frozen registry and code; it is not a retroactive preregistration.
Existing tables, figures, labels and checkpoints are unchanged. A scope correction
in `reports/.../controls/SCOPE_RECOVERY.md` distinguishes the actual unified registry
from generic V4-only wording in the reused report template.

The resumed evaluator uses the original frozen evaluation functions and cached
predictions. It does not call any trainer or paid API. Hashes of all280 registered
encoder/context checkpoint paths are recorded before evaluation and checked again
afterward. Three new recovery regression tests went RED before implementation;
the recovery preflight passed11tests. An existing `summary.csv` alone is no longer
accepted by the recovery path as evidence of completion.

To resume evaluation only, with no retraining:

```sh
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_evaluation_recovery --stage preflight
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_evaluation_recovery --stage run --workers 2
```

Progress log: `artifacts/unified_expanded_20261208_v1/evaluation_recovery_v2.log`.
`pipeline_status.json` now distinguishes completed training from active/failed/
completed evaluation. The original failed log is preserved.

Final status is complete for both training and evaluation. Checkpoint hashes were
verified after evaluation. Publication instructions and byte-verified archive
inventory are in `ISC-CI_LLM_validation/inputs/unified_expanded_20261209_README.md`.
