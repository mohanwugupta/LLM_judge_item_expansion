# ISC Practical Replication Results

Update: see `ISC_CLEANROOM_AUDIT.md` for the subsequent isolated runs and explicit
noise-procedure correction. Cell29does supply the71-repeat recipe; it is not
unavailable. The previous scoped review is stale after the corrected ledger
hash and is not current training authorization. Historical numeric results below
remain valid descriptions of their respective literal/repaired conditions.

2026-11-22. ISC only, not ISC-CI. Companion:
[discrepancy ledger](ISC_DISCREPANCY_LEDGER.md). All70reference-only repair fits
finished in a new namespace; previous models and scientific results preserved.

## What Was Fixed

- Explicit main-reference architecture, Adam.05,batch64,30epochs; original350
  objects,2541semantic/355auxiliary outputs,36tasks and original numeric labels.
- Comparison control now matches the main model's enabled hidden biases, removing
  a confound in the original comparison loader. Original complement targets kept.
- Task learning genuinely freezes pretrained parameters; only16weights per cue
  change. Complete16D task bias and size column33are transferred correctly.
- Actual epoch numbering and isolated metric RNG; declared training-only stopping
  and plateau guards, without behavioral parameter selection.
- All234triplets mapped through a versioned, category-checked reconstruction.
  Four exhaustive prybar/sweatshirt mappings retained; other qualifier assumptions
  documented. No mapping chosen based on predictions.

The final structural audit favors variant3: distinct requested names stay
distinct (prybar=crowbar2,sweat shirt=sweater2). Other variants alias names across
trials, although no trial contains collapsed options. This is an explicit
post-run identity-consistency finding, not outcome-based selection. All variant
predictions remain available; exact author mappings are not claimed recovered.

## What Replicated

| Core ISC RSA | Released ten | Fresh ten |
| --- | ---: | ---: |
| Independent | .376618 | .367443 |
| Dependent | .523999 | .507949 |

The frozen core tolerance passes. Hierarchical category structure and the main
size-geometry patterns also recover. All72provided-table ANOVA values reproduce
within5e-7. This older phase reanalysed supplied tables; the subsequent clean-room
phase additionally executes the supplied cell29noisy-evaluation recipe.

## What Remains Different

| Evaluation | Result | Interpretation |
| --- | --- | --- |
| Original triplets, ten individual models | Released65.21-65.26%; fresh63.68-63.76%, across mapping variants | Fresh/released gap is small, but both miss saved72.65%/paper76.07%. Not near-human behavioral replication. |
| Mean-RDM ensemble triplets | Released65.81%; fresh64.53%, all four mappings | Ensemble is not an additional model seed. No hidden-coordinate averaging. |
| Bias-matched complement control,30epochs | Within.384201/across.618288; mean directional tail.00585 | Confound fixed, original null still not recovered. No epoch search followed. |
| Corrected frozen E3 control | MAE.257323released-base/.257927fresh-base;0/20reach.18 | Does not reproduce literal all-network relearning. Plateaus retained and labeled honestly. |
| Corrected A5 geometry | Largely unchanged, unlike literal replay | Correct freezing changes the apparent effect; not a successful repair of the paper effect. |

Item/seed bootstrap intervals and all mapping variants are in
`triplet_intervals.csv`. For variant0, released agreement=.65214,
95%interval[.60384,.69787]; fresh=.63718,[.58929,.68420]. These are descriptive
crossed item/seed intervals, not a formal equivalence test or participant ceiling.

Both bases begin with near-saturated size-context activity. Mean sigmoid
derivatives are.000576released/.003553fresh. Optimizing pre-sigmoid cue weights
therefore has limited local gradient sensitivity, while the direct hub-output
path is fixed. These are plausible constraints, not a proven single explanation.
Freezing, bias transfer and RNG repairs co-occur; no causal percentage is assigned.
The source's bounded sigmoid cue-weight search is not silently replaced with an
unverified direct-activity optimizer.

## Practical Decision

**Proceed with native feature-space and core-representation comparisons, with
explicit limitations. Do not claim all original behavioral/control results have
replicated.** This is the investigator-authorized practical judgment, not a
retroactive preregistration or full-paper equivalence claim.

The old full-paper gate remains false. A separately hashed practical review
permits an explicit opt-in:

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py \
  --accept-documented-isc-limitations --stage train --allow-unreviewed
```

No additional alternative-feature fits were launched in this remediation.
Existing Qwen32labels are preserved; full V4 ensembles remain deferred. Human
behavior remains an external test, not a source of tuning. If behavioral prediction
is the next primary claim, the remaining mismatches must accompany that claim.

## Reproduction

```bash
export PYTHONPATH=ISC-CI_LLM_validation:$PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m semantic_retraining.isc_remediation --stage all --workers 4
python -m semantic_retraining.isc_remediation_report
python -m pytest -q ISC-CI_LLM_validation/tests
```

New outputs:
`ISC-CI_LLM_validation/artifacts/semantic_retraining_isc_remediation_v2_20261122/`.
Contains frozen protocol,70checkpoint manifests, item predictions, training
curves, mapping variants, scalar summaries, bootstrap intervals and the generated
full results report. CPU Python3.11.8/Torch2.8.0/NumPy2.2.6/pandas2.3.2.

Tests:290passed in30.32s. Temporary compatibility dependencies were isolated,
not globally installed: pingouin.5.5/pandas_flavor.7.0 and llvmlite.45.1for
Numba.62.1. Supply compatible dependencies when reproducing in another environment.
