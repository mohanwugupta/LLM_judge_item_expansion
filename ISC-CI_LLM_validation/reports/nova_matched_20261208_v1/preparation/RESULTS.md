# NOVA Matched-Domain Preparation

## Status

Phase1 and offline cost planning are complete. No paid NOVA task classification or primary model training has run. This is not a completed cognitive-model experiment. All20 ISC and40 ISC-CI fits remain gated on validated NOVA labels.

## Domain and Provenance

All five Stage1 sources use the same277 independently rechecked original ISC objects. The common independently verified ISC-CI projection contains228 objects. Original IDs, auxiliary size/category targets and compact name-identity outputs are preserved. No missing stimuli are imputed or renamed. Features with no positives in this domain alone were dropped.

Pinned NOVA source: Knowledge-and-Concepts-Lab/llm-norms-cogsci2025 commit `f79c0936fbdff695bf7d33d018b050603466b324`. Its matrix is787x8202; the paper reports786 concepts. This discrepancy remains unresolved and no row was arbitrarily deleted. NOVA retains original human positives; Flan screens missing associations and GPT verifies proposed additions. It is not an independent human verification of every cell. See [paper](https://doi.org/10.1111/tops.70037) and [source](https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025).

## Raw Feature Inventories

| condition   |   objects |   features |   positive_cells |    density |   singletons |   singleton_fraction |   effective_dimension |   mean_prevalence |   within_overlap |   between_overlap |   within_cosine |   between_cosine |   sampled_mean_feature_covariance |   sampled_mean_absolute_feature_covariance |   sampled_category_residual_covariance |   sampled_triple_conjunction_rate |   feature_pair_sample_size |   empty_objects |   finite_geometry_pairs |   total_geometry_pairs |   human_rdm_spearman |
|:------------|----------:|-----------:|-----------------:|-----------:|-------------:|---------------------:|----------------------:|------------------:|-----------------:|------------------:|----------------:|-----------------:|----------------------------------:|-------------------------------------------:|---------------------------------------:|----------------------------------:|---------------------------:|----------------:|------------------------:|-----------------------:|---------------------:|
| human       |       277 |       2460 |            29947 | 0.0439479  |          276 |             0.112195 |               21.5831 |          12.1736  |         74.1728  |          4.62255  |       0.668594  |       0.0455385  |                       0.000155109 |                                0.00418446  |                            2.10052e-05 |                       7.31898e-05 |                       4096 |               0 |                   38226 |                  38226 |             1        |
| v5          |       277 |      10239 |            14634 | 0.00515972 |         8406 |             0.820979 |              225.787  |           1.42924 |          2.78059 |          0.231882 |       0.0570377 |       0.00465838 |                      -5.76234e-06 |                                4.69483e-05 |                           -4.1269e-06  |                       0           |                       4096 |               0 |                   38226 |                  38226 |             0.383853 |
| v6          |       277 |      11252 |            55128 | 0.0176873  |         4001 |             0.355581 |               52.3189 |           4.8994  |         80.7194  |          3.18853  |       0.403915  |       0.0167923  |                       6.43403e-05 |                                0.000612313 |                            9.84832e-06 |                       0           |                       4096 |               0 |                   38226 |                  38226 |             0.60899  |
| v6_random   |       277 |      11252 |            55128 | 0.0176873  |         4045 |             0.359492 |               55.1866 |           4.8994  |         79.1934  |          3.35539  |       0.395585  |       0.0176863  |                       2.1678e-05  |                                0.000554492 |                            2.95838e-05 |                       5.28824e-06 |                       4096 |               0 |                   38226 |                  38226 |             0.625107 |
| nova        |       277 |       6993 |           202267 | 0.10442    |          716 |             0.102388 |               25.4389 |          28.9242  |        407.189   |        202.537    |       0.55288   |       0.278067   |                       0.00140124  |                                0.00729316  |                            0.0006225   |                       0.00149481  |                       4096 |               0 |                   38226 |                  38226 |             0.576787 |

Correlations are descriptive raw feature-RDM agreement, not new learned-model or human-behavior results. No hidden-unit coordinates are aligned across networks.

## Frozen Behavioral Coverage

| task            | dataset                           |   original_items |   retained |   excluded |   excluded_fraction | reason                                                                            |
|:----------------|:----------------------------------|-----------------:|-----------:|-----------:|--------------------:|:----------------------------------------------------------------------------------|
| induction       | Bhatia - Exp 1                    |              132 |        100 |         32 |            0.242424 | At least one original stimulus is not in the verified common228-object projection |
| induction       | Bhatia - Exp 3                    |              124 |         72 |         52 |            0.419355 | At least one original stimulus is not in the verified common228-object projection |
| induction       | Han - Exp 2                       |              759 |        664 |         95 |            0.125165 | At least one original stimulus is not in the verified common228-object projection |
| induction       | Osherson - Exp 4                  |               10 |          6 |          4 |            0.4      | At least one original stimulus is not in the verified common228-object projection |
| induction       | Rips                              |               42 |         32 |         10 |            0.238095 | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Conclusion Typicality             |             1000 |        518 |        482 |            0.482    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Monotonicity                      |             1000 |        564 |        436 |            0.436    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Non-Monotonicity (Cross-Category) |             1000 |        542 |        458 |            0.458    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Non-Monotonicity (In-Category)    |             1000 |        579 |        421 |            0.421    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Premise Diversity                 |             1000 |        533 |        467 |            0.467    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Premise-Conclusion Similarity     |             1000 |        618 |        382 |            0.382    | At least one original stimulus is not in the verified common228-object projection |
| phenomena       | Thematic Match                    |             1000 |        652 |        348 |            0.348    | At least one original stimulus is not in the verified common228-object projection |
| thematic        | thematic                          |               58 |         41 |         17 |            0.293103 | At least one original stimulus is not in the verified common228-object projection |
| nonmonotonicity | nonmonotonicity                   |               80 |         52 |         28 |            0.35     | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Birds                             |              435 |        378 |         57 |            0.131034 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Clothing                          |              406 |        253 |        153 |            0.376847 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Fish                              |              253 |        171 |         82 |            0.324111 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Insects                           |              325 |        210 |        115 |            0.353846 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Mammals                           |              435 |        351 |         84 |            0.193103 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Reptiles                          |              190 |        120 |         70 |            0.368421 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Tools                             |              351 |        105 |        246 |            0.700855 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Vehicles                          |              351 |        276 |         75 |            0.213675 | At least one original stimulus is not in the verified common228-object projection |
| similarity      | Weapons                           |              171 |         45 |        126 |            0.736842 | At least one original stimulus is not in the verified common228-object projection |
| asymmetry       | asymmetry                         |               50 |         34 |         16 |            0.32     | At least one original stimulus is not in the verified common228-object projection |
| context         | context                           |               41 |         14 |         27 |            0.658537 | At least one original stimulus is not in the verified common228-object projection |

The frozen item list was saved before consulting historical model predictions. The retained/excluded human distributions and exact missing stimuli are saved separately. Historical predictions are restricted to these same items and rating mappings are refitted using cross-validation. Historical models still have different training domains. Severe exclusions in context, tools and weapons limit generalization; these comparisons must not be presented as full-domain replications.

## Task Classification and Cost

Exact reused labels: 246; unresolved: 6747. Expected cost $1.247; conservative bound $9.532. A separate authorization is required. No existing budget allowance has been repurposed or modified. The forecast covers batches8, uncertainty adjudication and bounded replacements. It uses conservative existing input pricing and output caps; actual charges depend on usage. The exact requests, token assumptions and source hashes are in classification_feasibility. Luna task names reconstruct33 named classes; their numeric correspondence to the original human task IDs is not independently verified. Reused uncertainty stays uncertain; automated labels are not human-validated.

## Training Deviations and Exposure

Native ISC constructor and updates are reused with277 object inputs and name outputs, 36 tasks,64D hub,16D task layer,128D dependent layer,Adam.05,batch64,40epochs. The previously approved full-target parser correction is retained; the literal released dropped-last-feature bug is not reproduced. For human ISC-CI, original response count>3 is applied per cell before either object-prevalence filter. The filtered threshold is >=4 positive objects, not four judges. Unfiltered means every eligible nonempty feature. ISC-CI uses frozen epoch40 embeddings,128D layers,400epochs,1024episodes/epoch,batch128,.001 and original zero padding. No support-padding intervention is included.

| condition   |   minimum |   objects |   features |   singleton_features |   positive_cells |   empty_objects |   episodes_per_feature |   expected_one_shot_fraction |   human_rater_cutoff_strictly_greater_than |
|:------------|----------:|----------:|-----------:|---------------------:|-----------------:|----------------:|-----------------------:|-----------------------------:|-------------------------------------------:|
| human       |         4 |       228 |        325 |                    0 |             6228 |               0 |              1260.31   |                     0.5      |                                          3 |
| human       |         1 |       228 |       1036 |                  473 |             7270 |               0 |               395.367  |                     0.728282 |                                          3 |
| v5          |         4 |       228 |        364 |                    0 |             2497 |               0 |              1125.27   |                     0.5      |                                        nan |
| v5          |         1 |       228 |       8938 |                 7370 |            12555 |               0 |                45.8268 |                     0.912285 |                                        nan |
| v6          |         4 |       228 |       3758 |                    0 |            36368 |               0 |               108.994  |                     0.5      |                                        nan |
| v6          |         1 |       228 |       9885 |                 3529 |            46101 |               0 |                41.4365 |                     0.678503 |                                        nan |
| v6_random   |         4 |       228 |       3751 |                    0 |            36357 |               0 |               109.198  |                     0.5      |                                        nan |
| v6_random   |         1 |       228 |       9886 |                 3569 |            46101 |               0 |                41.4323 |                     0.680508 |                                        nan |
| nova        |         4 |       228 |       4872 |                    0 |           152484 |               0 |                84.0722 |                     0.5      |                                        nan |
| nova        |         1 |       228 |       6628 |                  814 |           155553 |               0 |                61.7984 |                     0.561406 |                                        nan |

At fixed400epochs, filtered NOVA gets about84 episodes per feature versus1260 for filtered human. Matching that human exposure would require about5996 NOVA epochs. The sensitivity plan records intermediate800/1600 checkpoints; it does not authorize an automatic extension.

## Inherited Random Control Limitation

{
  "objects": 277,
  "features_in_union": 11297,
  "row_margins_equal": true,
  "column_margins_equal": false,
  "columns_with_changed_counts": 2626,
  "column_count_l1_difference": 3122,
  "maximum_column_count_difference": 6,
  "interpretation": "Inherited full350-domain margin-matched completion null, then restricted to the same277 objects; do not claim exact feature-margin matching on this restricted domain."
}

This inherited control is retained, not silently regenerated. Source-preserving fresh matched-domain NOVA degree-null controls are separately prespecified in the later ablation plan.

## Remaining Execution

Authorize and collect unresolved NOVA labels with the existing transactional ledger; import complete labels. Then run all-source seed0 training and native scorer checks before seeds1-3, regardless of behavioral favorability. New behavioral evaluation, original ISC controls/triplets, checkpoint learning curves, ablation construction/training and final synthesis are pending. Offline ablation primitives and grouping rules are implemented and tested; no ablation matrices or neural ablations have run. No V7 collection or additional feature judging is authorized.
