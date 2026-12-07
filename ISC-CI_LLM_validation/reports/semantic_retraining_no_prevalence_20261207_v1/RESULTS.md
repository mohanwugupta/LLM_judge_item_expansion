# Matched ISC40 -> ISC-CI Results

52 matched models and eight frozen released/reconstructed references. Stage1:350 objects,40 epochs. Stage2:original293-object convention, no prevalence cutoff beyond nonempty contexts, with capped-support sampling and frozen400-epoch protocol.
The 40-epoch choice followed inspection of earlier training and human-triplet results: post-hoc sensitivity analysis, not preregistered confirmation.
Stage2 uses each model's own feature space; no cross-condition training grid. Features are context labels, not the33 Stage1 semantic task categories.
The released projection reuses13 original rows and includes27 aliases without independent semantic verification. It is preserved as release provenance, not new ground truth. Verified-object sensitivity results are separate.
Original zero padding, raw frozen sigmoid embeddings, scoring and external human trials are unchanged. Source-only zeros remain unjudged outside generated membership. Empty-object counts are in coverage.csv, not silently dropped.
Four paired semantic/downstream seeds per new condition. Released and reconstructed-reference downstream seeds share the same released semantic table; their seed uncertainty does not include independent semantic pretraining.

## Nonmonotonicity

| Condition | Argument-2 preference | 95% interval |
|---|---:|---:|
| released | 79.7% | 62.8%-95.6% |
| original_reconstructed | 78.8% | 70.6%-85.9% |
| Human ISC40 -> human ISC-CI | 12.2% | 6.9%-18.8% |
| Luna V3 A | 16.9% | 10.0%-25.0% |
| Luna V3 B | 19.7% | 12.8%-27.5% |
| Luna V3 C | 12.8% | 7.5%-18.8% |
| Luna V3.1 A | 12.8% | 6.9%-19.7% |
| Luna V3.1 B | 15.9% | 10.0%-21.9% |
| Luna V3.1 C | 16.9% | 11.2%-23.1% |
| V4 A - Original threshold (>0) | 15.6% | 8.8%-23.4% |
| V4 A - Stricter threshold (>=1) | 12.2% | 7.5%-17.5% |
| V4 B - Original threshold (>0) | 20.9% | 13.8%-28.7% |
| V4 B - Stricter threshold (>=1) | 20.6% | 12.8%-29.1% |
| V4 C - Original threshold (>0) | 18.8% | 11.2%-26.9% |
| V4 C - Stricter threshold (>=1) | 13.4% | 6.9%-21.9% |

## Three Evaluation Levels

| Condition | Input object RDM vs human | Frozen semantic RDM vs released | ISC-CI context RDM vs released | ISC-CI membership-logit agreement |
|---|---:|---:|---:|---:|
| Human ISC40 -> human ISC-CI | 0.998 | 0.697 | 0.736 | 0.568 |
| Luna V3 A | 0.352 | 0.172 | 0.282 | 0.234 |
| Luna V3 B | 0.313 | 0.110 | 0.266 | 0.243 |
| Luna V3 C | 0.284 | 0.138 | 0.264 | 0.227 |
| Luna V3.1 A | 0.319 | 0.175 | 0.257 | 0.229 |
| Luna V3.1 B | 0.461 | 0.264 | 0.402 | 0.286 |
| Luna V3.1 C | 0.373 | 0.170 | 0.305 | 0.268 |
| V4 A - Original threshold (>0) | 0.315 | 0.168 | 0.254 | 0.230 |
| V4 A - Stricter threshold (>=1) | 0.315 | 0.174 | 0.258 | 0.234 |
| V4 B - Original threshold (>0) | 0.458 | 0.236 | 0.385 | 0.292 |
| V4 B - Stricter threshold (>=1) | 0.458 | 0.236 | 0.382 | 0.289 |
| V4 C - Original threshold (>0) | 0.371 | 0.175 | 0.302 | 0.252 |
| V4 C - Stricter threshold (>=1) | 0.371 | 0.178 | 0.305 | 0.254 |

All original task statistics, CV mapping errors, seed/item intervals, paired contrasts and item predictions are exported. Human feature judgments and behavioral observations never revise feature matrices or training settings.
Representation comparisons use RDMs and predictions only: hidden-unit coordinates are not averaged or aligned across independent networks. No paid calls or new labels were needed.

# ISC-CI Without a Feature-Prevalence Cutoff

Separate sensitivity analysis requested December 7, 2026. Historical results
and the default release-matched pipeline remain unchanged.

Retain every feature positive for at least one of the 293 released object rows.
The original rule was strictly more than three positive object rows (at least
four), not three judges. Remove that object-prevalence rule entirely. Exclude
all-zero columns because they cannot supply a positive support example. Keep
the separate human participant-frequency cutoff (>3) unchanged.

Reuse all 52 existing epoch-40 ISC encoders: 13 conditions, four seeds, only
matched encoder/context feature sources. No Stage 1 retraining or paid API calls.
Preserve the released object projection, original human tasks, scoring,
cross-validation, uncertainty analyses, and 400-epoch ISC-CI training schedule.
The epoch-40 choice was made after inspecting the earlier epoch extension.

For singleton features, cap a requested two-shot episode at one distinct
positive support object and fill the second slot with the original zero padding.
Never duplicate the positive object or fabricate judgments. Support objects are
excluded from queries. Features with at least two positives have exact native
episode-array and random-state parity. Embedding weights and their zero row
remain frozen. Save requested/effective shot counts for every new fit.

This intervention changes both feature inclusion and the effective shot mixture.
Singleton queries contain no remaining positive object. More context classes
also receive fewer episodes per class under the fixed training budget. These
effects preclude attributing any result uniquely to rare-feature content.
Unjudged source-only cells remain the existing operational zeros; this run
does not add applicability judgments. The released projection's unverified
aliases remain documented, with the same verified-object sensitivity analysis.

Released and reconstructed reference checkpoints retain their original context
inventories. Compare each new matched condition against its completed filtered
counterpart using paired item/seed uncertainty and unchanged paper statistics.
Qualitative simulations are summarized separately for each condition and seed.

Reproduce:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_rare_feature_sensitivity.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_rare_feature_sensitivity.py --stage all --workers 2
```

Outputs: `ISC-CI_LLM_validation/artifacts/semantic_retraining_no_prevalence_20261207_v1/`
and the identically named directory under `reports/`. Do not interpret a running
status as a completed comparison; final paired comparisons must also finish.


## Observed Context Retention

| Condition | Luna features before Stage2 | Retained contexts | Retained fraction | Empty objects |
|---|---:|---:|---:|---:|
| Human ISC40 -> human ISC-CI | human baseline | 1149 | not comparable | 0 |
| Luna V3 A | 36183 | 29787 | 82.32% | 0 |
| Luna V3 B | 34376 | 27981 | 81.40% | 0 |
| Luna V3 C | 30656 | 24990 | 81.52% | 0 |
| Luna V3.1 A | 35177 | 28978 | 82.38% | 0 |
| Luna V3.1 B | 15145 | 12806 | 84.56% | 0 |
| Luna V3.1 C | 31168 | 25274 | 81.09% | 0 |
| V4 A - Original threshold (>0) | 35177 | 27718 | 78.80% | 0 |
| V4 A - Stricter threshold (>=1) | 35177 | 27711 | 78.78% | 0 |
| V4 B - Original threshold (>0) | 15145 | 12434 | 82.10% | 0 |
| V4 B - Stricter threshold (>=1) | 15145 | 12432 | 82.09% | 0 |
| V4 C - Original threshold (>0) | 31168 | 24686 | 79.20% | 0 |
| V4 C - Stricter threshold (>=1) | 31168 | 24682 | 79.19% | 0 |
