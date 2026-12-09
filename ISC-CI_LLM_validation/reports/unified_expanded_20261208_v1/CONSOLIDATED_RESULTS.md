# Unified and Expanded ISC / ISC-CI

All registered primary models have completed fixed ISC40 and ISC-CI400 training.

## Reuse and Original Replication

{
  "control_adaptations_new": 96,
  "control_adaptations_reused": 24,
  "control_adaptations_total": 120,
  "isc_new": 25,
  "isc_reused": 15,
  "isc_total": 40,
  "iscci_new": 224,
  "iscci_reused": 16,
  "iscci_total": 240
}

Original released/reconstructed references are evaluated on the same common trials. Existing original ISC triplet/control reports remain in the prior NOVA/V6 comparison directories; source mappings and release limitations remain unchanged.

## Unified, Matched, and Expanded Comparisons

The primary result table is `unified_summary_with_paired_item_seed_intervals.csv`; contrasts are in `statistics/paired_contrasts.csv`. Every dataset is retained separately. `unified_summary_per_seed.csv` joins input, semantic and context-dependent geometry with human predictions. Maximum coverage has separate statistics and cannot be read as paired performance.

Descriptive macro-average correlations across datasets and seeds (uncertainty remains in the dataset tables):

```text
task                                                                induction  similarity
condition                                                                                
historical_human_min1                                                   0.467       0.560
historical_human_min4                                                   0.463       0.580
human277_expanded277_locked_to_restricted228_min1                       0.568       0.562
human277_expanded277_locked_to_restricted228_min4                       0.535       0.534
human277_expanded277_min1                                               0.565       0.561
human277_expanded277_min4                                               0.524       0.530
human277_restricted228_min1                                             0.557       0.571
human277_restricted228_min4                                             0.497       0.548
human350_expanded350_locked_to_restricted293_min1                       0.433       0.543
human350_expanded350_locked_to_restricted293_min4                       0.427       0.528
human350_expanded350_min1                                               0.464       0.547
human350_expanded350_min4                                               0.429       0.514
human350_restricted293_min1                                             0.491       0.564
human350_restricted293_min4                                             0.447       0.528
nova277_expanded277_locked_to_restricted228_min1                        0.374       0.463
nova277_expanded277_locked_to_restricted228_min4                        0.420       0.474
nova277_expanded277_min1                                                0.364       0.466
nova277_expanded277_min4                                                0.397       0.473
nova277_restricted228_min1                                              0.395       0.493
nova277_restricted228_min4                                              0.423       0.494
nova787_expanded787_locked_to_intersection277_min1                      0.391       0.462
nova787_expanded787_locked_to_intersection277_min4                      0.394       0.463
nova787_expanded787_locked_to_restricted228_min1                        0.344       0.460
nova787_expanded787_locked_to_restricted228_min4                        0.452       0.467
nova787_expanded787_min1                                                0.409       0.458
nova787_expanded787_min4                                                0.368       0.455
nova787_intersection277_min1                                            0.286       0.476
nova787_intersection277_min4                                            0.366       0.486
nova787_matched_vocab_intersection277_locked_to_restricted228_min1      0.422       0.485
nova787_matched_vocab_intersection277_locked_to_restricted228_min4      0.416       0.486
nova787_matched_vocab_intersection277_min1                              0.379       0.480
nova787_matched_vocab_intersection277_min4                              0.462       0.484
nova787_matched_vocab_restricted228_min1                                0.450       0.493
nova787_matched_vocab_restricted228_min4                                0.438       0.486
nova787_restricted228_min1                                              0.340       0.481
nova787_restricted228_min4                                              0.359       0.487
nova787_verified_aux_restricted228_min1                                 0.326       0.488
nova787_verified_aux_restricted228_min4                                 0.350       0.488
original_reconstructed                                                  0.514       0.593
random277_expanded277_locked_to_restricted228_min1                      0.225       0.328
random277_expanded277_locked_to_restricted228_min4                      0.261       0.315
random277_expanded277_min1                                              0.227       0.328
random277_expanded277_min4                                              0.239       0.315
random277_restricted228_min1                                            0.251       0.338
random277_restricted228_min4                                            0.237       0.322
released                                                                0.530       0.592
v5277_expanded277_locked_to_restricted228_min1                          0.420       0.319
v5277_expanded277_locked_to_restricted228_min4                          0.461       0.461
v5277_expanded277_min1                                                  0.386       0.300
v5277_expanded277_min4                                                  0.464       0.445
v5277_restricted228_min1                                                0.354       0.320
v5277_restricted228_min4                                                0.439       0.463
v6277_expanded277_locked_to_restricted228_min1                          0.490       0.544
v6277_expanded277_locked_to_restricted228_min4                          0.501       0.524
v6277_expanded277_min1                                                  0.476       0.535
v6277_expanded277_min4                                                  0.494       0.530
v6277_restricted228_min1                                                0.474       0.542
v6277_restricted228_min4                                                0.465       0.528
v6350_expanded350_locked_to_restricted293_min1                          0.509       0.516
v6350_expanded350_locked_to_restricted293_min4                          0.505       0.509
v6350_expanded350_min1                                                  0.487       0.504
v6350_expanded350_min4                                                  0.480       0.506
v6350_restricted293_min1                                                0.504       0.531
v6350_restricted293_min4                                                0.516       0.515
```

See `controls/summary.csv` for original-task control recovery, and `representations/original_triplet_statistics.csv` for ISC triplets. Original size/category supervision and source labels remain fixed on verified overlap.

## Data and Limitations

{
  "objects": 787,
  "semantic_features": 7871,
  "numeric_auxiliary_complete": true,
  "verified_source_targets_preserved": 277,
  "previous_task_assignments_preserved": 6997,
  "semantic_uncertain": 4037,
  "semantic_out_of_inventory": 278,
  "size_uncertain": 173,
  "category_uncertain": 54,
  "uncertainty_not_used_to_exclude_primary_objects": true,
  "automated_not_human_validated": true,
  "accounted_collection": {
    "accounted_usd": 0.3401455,
    "remaining_usd": 19.6598545,
    "requests": 347,
    "reserved_usd": 0.0,
    "run_cap_usd": 20.0,
    "settled_usd": 0.3401455,
    "states": {
      "complete": 347
    }
  }
}

NOVA787 is the published row count; the paper reports786.331 globally empty feature columns are audited rather than trained. New auxiliary labels are category-aware automated extensions, not human ground truth. Uncertainty is retained, not a new training category. The verified-only auxiliary sensitivity masks supervision, not concepts.

The matched randomization preserves margins and K10 constraints but is one finite-chain realization; seed intervals do not quantify random-matrix variation. Expansion changes context exposure per feature under the frozen schedule. Feature-locked comparisons isolate vocabulary where feasible, not every sampler change.

Thematic and nonmonotonicity preference is not human directional agreement; continuous margins and constant-choice baselines are reported separately. Neither favorable geometry nor a general argument preference proves behavioral recovery. The1424 selected NOVA human triplets were unavailable in the published matrix repository; no responses were reconstructed.
