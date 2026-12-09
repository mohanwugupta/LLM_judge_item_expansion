# Experiment 1.1 Results

## Research Question and Scope

Which environmental properties are candidate explanations for the fixed-pipeline behavioral differences? Phase0 and Experiment1.1 only are complete. No new cognitive models, behavioral predictions or provider calls were made. Statistical feature-reconstruction fits are diagnostics, not ISC/ISC-CI training.

## Measurement and Integrity

Twenty requested source/domain views reduce to16distinct active-matrix analyses. Seven named sources are overlapping deterministic environments, not seven independent draws. Original context norms verify385features on293rows and325eligible>=4contexts on228verified objects. Human context norms do not cover all277objects. Full-domain analyses are separate.

Independent, parity and pairwise-only synthetic controls validate the distinction between covariance and connected information. Stratified pair tables carry inclusion weights. Triple calibration uses24fixed-seed random triples across four prevalence strata with64pairwise-null draws each. All modeling choices are independent of human behavioral outcomes.

## Common228 Characterization

```text
  environment  active_features  density_active  singleton_fraction  effective_dimension  min4_features  min4_compatible_contexts  min4_query_entropy_bits
    human_isc             1991          0.0516              0.1231              19.5170           1406                   87.5835                   0.3384
           v5             8938          0.0062              0.8246             189.0537            364                    8.2188                   0.1009
           v6             9885          0.0205              0.3570              46.0336           3758                  141.3438                   0.2187
    random_v6             9885          0.0205              0.3570              48.9156           3758                  137.5693                   0.2290
      nova277             6628          0.1029              0.1228              26.6839           4872                  514.2847                   0.8569
      nova787             6628          0.1029              0.1228              26.6839           4872                  514.2847                   0.8569
human_context              385          0.0729              0.0000              14.9886            325                   24.0405                   0.5125
```

Compatible contexts and query entropy use equally weighted compatible features under an explicitly descriptive support-sampling protocol. They are NOT the sampler-correct posterior or an analytic experience-distribution solution. Lower entropy is not automatically better cognition.

## Observation1: What Randomization Does Not Preserve

```text
    domain  exact_object_margins  exact_feature_margins  source_v5_positives_preserved  positive_cells  added_cells  lost_positive_cells  fraction_all_positives_moved  fraction_added_positives_moved  source_positive_fraction  symmetric_cell_changes
 common228                  True                   True                           True           46101        33546                11357                        0.2464                          0.3386                    0.2723                   22714
matched277                  True                   True                           True           55128        40494                13115                        0.2379                          0.3239                    0.2655                   26230
```

```text
    domain              metric  weighted_absolute_entry_change  entry_rank_correlation  sampled_pairs
 common228          covariance                          0.0002                  0.9602          12000
 common228         correlation                          0.0088                  0.9623          12000
 common228 category_covariance                          0.0002                  0.4328          12000
 common228       object_cosine                          0.0106                  0.9006          25878
 common228      object_jaccard                          0.0067                  0.9018          25878
 common228      object_overlap                          1.9990                  0.9027          25878
matched277          covariance                          0.0001                  0.9734          12000
matched277         correlation                          0.0062                  0.9738          12000
matched277 category_covariance                          0.0001                  0.4477          12000
matched277       object_cosine                          0.0090                  0.8865          38226
matched277      object_jaccard                          0.0056                  0.8873          38226
matched277      object_overlap                          1.6881                  0.8924          38226
```

Matching margins does not match individual pairwise entries, redundancy, category relationships or semantic validity. The null keeps V5 source positives fixed and randomizes only completion edges inside K10 constraints. Comparable global human-NORM RDM correlations are therefore compatible with substantial behavioral differences; they are not evidence that the pairwise geometry is exactly matched.

## Higher-Order Evidence and Its Limits

```text
  environment  mean_connected_bits  calibrated_mean_excess_bits  calibrated_above_null95_fraction  mean_feature_logloss_gain
    human_isc               0.0029                       0.0005                            0.0000                     0.0006
           v5               0.0018                      -0.0007                            0.0000                    -0.0001
           v6               0.0026                       0.0008                            0.0417                     0.0012
    random_v6               0.0025                       0.0010                            0.0417                    -0.0001
      nova277               0.0019                      -0.0008                            0.0000                     0.0004
      nova787               0.0019                      -0.0008                            0.0000                     0.0004
human_context               0.0027                       0.0001                            0.0000                     0.0037
```

Raw conjunctions, CMI, coherent clusters and spectral modes are not interchangeable with irreducible three-way information. The fitted three-variable maximum-entropy residual is the targeted beyond-pairwise diagnostic. Its finite-sample calibration and sampled coverage do not establish that higher-order information explains the V6/random behavioral gap. Conditional feature-readout gains are small and depend on sampled predictors and regularization. Four-way dependence and category mixtures remain possible.

The mean_connected_bits column is a deliberately balanced prevalence-stratum sample mean, NOT a population-weighted estimate. See triple_design_weighted_estimates.csv for the design-weighted estimates and conditional sampling intervals. The calibrated subset is likewise a balanced diagnostic; its residual excess is not an environment-wide information total.

Held-out feature reconstruction also beats or fails a training-fold prevalence-only reference as follows (natural-log loss gains). The prevalence predictor never sees held-out labels:

```text
  environment  additive_gain_over_baseline  interaction_gain_over_baseline
human_context                       0.0662                          0.0699
    human_isc                       0.0681                          0.0688
      nova277                       0.0362                          0.0365
      nova787                       0.0362                          0.0365
    random_v6                       0.0500                          0.0499
           v5                       0.0133                          0.0132
           v6                       0.0596                          0.0608
```

## Observation2: Original Versus Unified Human Contexts

The actual293-row training sets use385versus1528contexts: 1063.9versus268.1nominal episodes/context, a3.97-fold difference. Common228eligibility is325versus1406; these are descriptive projections, not new training conditions. Exposure, competition, prevalence and content remain confounded.

```text
  environment                      field  raw_mean  standardized_mean  target_covered_fraction  target_bins  matched_bins                                                                                                method
    human_isc                     bridge    0.2063             0.2535                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
    human_isc      category_entropy_bits    0.2423             0.3638                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
    human_isc minority_category_fraction    0.0845             0.1237                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
human_context                     bridge    0.5846             0.5846                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
human_context      category_entropy_bits    0.8143             0.8143                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
human_context minority_category_fraction    0.2574             0.2574                   1.0000            6             6 Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection
```

Log2-prevalence reweighting above is an exploratory descriptor standardization, not a context-selection intervention. Coverage is explicit; unsupported target strata are not extrapolated. Original semantic-task IDs are unnamed groups, NOT automatically mapped to the reconstructed collection taxonomy.

## Observation3: NOVA, V6 and Leuven

NOVA has many more shared cross-category properties and more compatible contexts per support. Its diagnostic query entropy (0.857bits) exceeds V6 (0.219bits). These facts motivate an ambiguity/exposure hypothesis, not a causal attribution. Thematic correlation is -0.246 [-0.477,0.022]; always choosing argument2 already achieves97.6%majority agreement. Thus strong argument preference is not validated thematic understanding.

## Observation4: Expansion Without New Restricted Raw Structure

```text
    domain  shared_features  shared_assignment_changes  added_features  new_positive_assignments  restricted_geometry_identical  cosine_max_absolute_change
 common228             6993                          0            1209                         0                           True                      0.0000
matched277             6993                          0            1209                         0                           True                      0.0000
```

Adding NOVA concepts changes global feature prevalence, the population used to learn weights, auxiliary supervision and eligible full-domain contexts. It does not change the restricted raw relationships when added feature columns are empty on those objects. Changes in their learned predictions therefore cannot be attributed to new raw associations among the old objects alone. The existing6993-feature vocabulary control helps separate feature inventory from object exposure but does not identify a unique mechanism. All original ISC triplet mapping variants remain in the source tables.

## Evidence, Alternatives and Falsification

The evidence table records supporting/contradicting results, precedents, confounds and mutually diagnostic predictions for each account. Margin sufficiency is weakened within the observed fixed pipeline; an irreducible higher-order causal explanation is not established. Inventory/exposure and local pairwise/semantic organization are presently more directly supported candidates for controlled tests. A failed linear/logistic readout does not prove information absence.

## Reproducibility and Next Step

See SCIENTIFIC_SPECIFICATION.md, THEORETICAL_SYNTHESIS.md, COMPETING_EXPLANATIONS.md and PROPOSED_INTERVENTIONS.md. Every figure has a source CSV; full-domain tables, uncertainty estimands and source hashes are retained. No high-dimensional cross-environment regression was fit and no seeds were treated as independent environments. Proposed interventions are recommendations only. Stop after Experiment1.1.

The original nonmonotonicity stimuli were selected for model disagreement, not as a random sample of induction problems. This is a limitation of interpreting existing behavioral contrasts, not a reason to revise the stimuli. Consult LITERATURE_REVIEW.md for primary sources and WORKFLOW.md for reproduction.
