# NOVA Versus Existing ISC and ISC-CI Models

## Scope and Methods

Evaluated all8 completed NOVA ISC-CI checkpoints on the previously frozen human-item subset; reused34 historical condition/variant predictions, producing36 conditions with four seeds each. The12 primary conditions receive same-named support/query representational comparisons. No retraining, paid calls, feature changes, threshold selection or hidden-unit alignment. NOVA trained on277 ISC/228 ISC-CI objects; historical models trained on350/293. This is a common-evaluation-domain comparison, NOT a matched-training-domain causal test.

All original six human task families are scored by the existing code, with original paper measures separate from Pearson/Spearman correlations, CV rating errors and directional agreement. All8 NOVA original-scorer checks passed. Item predictions are saved before aggregation. Rating-scale mappings use five-fold CV. Intervals use2000 crossed cluster-item/seed bootstrap draws; CV predictions stay fixed inside resampling.13 paired primary contrasts are reported. No equivalence is inferred from overlapping intervals. Comparisons are exploratory and not multiplicity-adjusted. Original ISC triplets are additionally restricted per all documented mapping variants; no favorable variant is selected.

## Descriptive Overview

Similarity/induction are unweighted means across original domains/datasets within each seed, then means across four seeds. Other columns are original paper preference/selection measures, NOT all accuracies. Seed SD is descriptive; individual-dataset item/seed intervals are in the statistics tables.

| condition              |   asymmetry_mean |   context_mean |   induction_mean |   nonmonotonicity_mean |   similarity_mean |   thematic_mean |   asymmetry_seed_sd |   context_seed_sd |   induction_seed_sd |   nonmonotonicity_seed_sd |   similarity_seed_sd |   thematic_seed_sd |
|:-----------------------|-----------------:|---------------:|-----------------:|-----------------------:|------------------:|----------------:|--------------------:|------------------:|--------------------:|--------------------------:|---------------------:|-------------------:|
| historical_human_min4  |           0.7609 |         1      |           0.4632 |                 0.5096 |            0.5796 |          0.6707 |              0.0561 |            0      |              0.0962 |                    0.0808 |               0.0085 |             0.0945 |
| nova_min1              |           0.6304 |         0.9231 |           0.3946 |                 0.3413 |            0.4932 |          0.9024 |              0.0905 |            0.0628 |              0.0544 |                    0.0921 |               0.0046 |             0.0199 |
| nova_min4              |           0.5652 |         0.9615 |           0.4227 |                 0.4471 |            0.4937 |          0.9207 |              0.0615 |            0.0444 |              0.0779 |                    0.0791 |               0.0148 |             0.0307 |
| original_reconstructed |           0.7609 |         0.9231 |           0.5136 |                 0.7596 |            0.5929 |          0.811  |              0.0833 |            0.0888 |              0.0295 |                    0.0484 |               0.0029 |             0.0728 |
| released               |           0.8043 |         0.8269 |           0.5297 |                 0.774  |            0.5919 |          0.8902 |              0.0561 |            0.1586 |              0.0646 |                    0.1925 |               0.0082 |             0.0809 |
| v5_nli_min4            |           0.5543 |         0.7885 |           0.4441 |                 0.6106 |            0.4485 |          0.6037 |              0.0652 |            0.1706 |              0.024  |                    0.0973 |               0.0264 |             0.1441 |
| v6_k10_min4            |           0.5326 |         0.9808 |           0.516  |                 0.4856 |            0.515  |          0.1768 |              0.1522 |            0.0385 |              0.0276 |                    0.0426 |               0.0232 |             0.0541 |
| v6_k10_random_min4     |           0.4457 |         1      |           0.3326 |                 0.5192 |            0.3453 |          0.2805 |              0.0964 |            0      |              0.0492 |                    0.0929 |               0.0255 |             0.1787 |

## Interpretation

The point estimates are mixed, not a uniform NOVA improvement. Filtered NOVA has lower similarity and induction prediction than the reused human baseline and V6. It strongly restores the thematic argument-2 preference relative to V6, but that must not be confused with recovering item-level human judgment structure. NOVA thematic continuous-score correlations are negative at the point estimate, whereas the released model has a positive correlation. Nonmonotonicity argument-2 preference remains below the released model. These findings do not identify a unique mechanism or remove the training-domain confound.

Thematic/nonmonotonicity human majorities are strongly imbalanced on the retained subset. Constant argument-2 response agrees with97.6%/96.2% of those item majorities. This is a diagnostic baseline, not a proposed model or tuned threshold. High directional accuracy alone is weak evidence of item-level semantic recovery. The continuous-prediction figure, correlations and CV errors should be read alongside preference measures.

| task            |   items |   always_positive_directional_agreement |   always_negative_directional_agreement |   human_mean_argument2_rate |   human_mean_context_effect |   tied_human_items |
|:----------------|--------:|----------------------------------------:|----------------------------------------:|----------------------------:|----------------------------:|-------------------:|
| asymmetry       |      34 |                                  0.4118 |                                  0.5882 |                      0.4677 |                    nan      |                  1 |
| context         |      14 |                                  0.9286 |                                  0.0714 |                    nan      |                      0.4818 |                  0 |
| nonmonotonicity |      52 |                                  0.9615 |                                  0.0385 |                      0.731  |                    nan      |                  0 |
| thematic        |      41 |                                  0.9756 |                                  0.0244 |                      0.7127 |                    nan      |                  0 |

Raw-feature, semantic-activation and fully trained ISC-CI predictions are kept in separate files. The consolidated table uses common228-object raw/semantic RDMs and common named context probes for ISC-CI. Standalone ISC learning analyses also report277-object geometry. No individual hidden coordinates are aligned or averaged across networks. Geometry-behavior correlations across4/5 sources are descriptive and too small/confounded to establish a reliable surrogate benchmark. Human reliability and within-condition model-seed agreement are reported separately; neither is treated as a guaranteed noise ceiling.

## Coverage and Limitations

Retained nonmonotonicity52/80, thematic41/58, asymmetry34/50, context14/41. The context paper statistic uses only13 retained positive-human-effect items. Similarity tools/weapons lose70.1%/73.7% of original items; retained effects may not generalize to the full tasks. Full retained/excluded human distributions and exclusions remain in the frozen preparation report. NOVA3466 uncertain task labels remain automated and uncertain. The inherited random control is restricted from a350-object margin-matched null and is not an exact277-object column-margin match.

No original ISC control-learning retraining/Experiment2 or3 was launched in this comparison. The original ISC triplet evaluation and existing control-learning results remain distinct. No V7 collection, ablation training or exposure extension was launched.

## Files

- `figures/01_behavior_overview.png`: primary task overview.
- `figures/02_similarity_datasets.png`, `02_induction_datasets.png`: dataset-specific95% intervals.
- `figures/03_human_directional_agreement.png`: human agreement and constant-response baselines.
- `figures/04_thematic_continuous_predictions.png`: thematic item-level structure.
- `figures/05_continuous_prediction_differences.png`: per-seed descriptive correlation differences.
- `figures/06_semantic_learning.png`, `07_semantic_structure_learning.png`: learned semantic trajectories.
- `figures/08_membership_by_prevalence.png`, `09_representational_agreement.png`: shared-feature and representation diagnostics.
- `figures/10_original_isc_triplets.png`: all original mapping-variant results.
- `figures/summary_table.csv`: raw/semantic/ISC-CI agreement plus every primary behavioral dataset and intervals.
- `behavior/all_behavior_items.csv.gz`: all144 condition-seed item predictions; raw model/trial traces in artifacts.
- `statistics/summary.csv`, `paired_contrasts.csv`: all36-condition intervals and13 paired comparisons.
- `figures/paired_directional_agreement.csv`: additional paired item/seed intervals for directional accuracy.
- `representations/direct_similarity_items.csv.gz`: raw/semantic baselines, distinct from trained ISC-CI predictions.
- `behavior/human_reliability.csv`: available participant reliability, not manufactured ceilings.

## Reproduction

```sh
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage behavior
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage statistics --workers 4
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage geometry
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_stage1_comparisons
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage figures
```
