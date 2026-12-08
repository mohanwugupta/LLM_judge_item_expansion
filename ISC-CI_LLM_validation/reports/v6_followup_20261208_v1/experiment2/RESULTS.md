# NOVA compatibility

{
  "repository": "https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025",
  "commit": "f79c0936fbdff695bf7d33d018b050603466b324",
  "rows": 787,
  "features": 8202,
  "duplicate_rows": 0,
  "missing_cells": 0,
  "paper_title_concepts": 786,
  "reconciliation": "Actual release has 787 distinct nonmissing concepts. No justified extra row is identified; retain all release rows and explicitly report title mismatch.",
  "matched_isc350": 297,
  "coverage_status": {
    "exact": 297,
    "missing": 53
  },
  "matched_iscci293": 258,
  "taxonomy": "No NOVA-to-ISC33 task assignments provided. Existing auxiliary targets apply only to exactly mapped original objects.",
  "training_recommendation": "Not ready for full original-domain training: obtain coverage for missing original objects and automate explicit task labels first. Do not fill absent objects with zero or synonyms.",
  "interpretation": "Raw cosine/mean-premise thematic diagnostics are not ISC-CI behavior. No NOVA models trained.",
  "alias_policy": "Only Unicode NFC, case and whitespace normalization; no plural stemming, near-synonyms, manual disambiguation or 293-row inferred alias substitution."
}

| condition     |   objects |   features |   positive_cells |    density |   singletons |   singleton_fraction |   effective_dimension |   mean_prevalence |   within_overlap |   between_overlap |   within_cosine |   between_cosine |   sampled_mean_feature_covariance |   sampled_mean_absolute_feature_covariance |   sampled_category_residual_covariance |   sampled_triple_conjunction_rate |   feature_pair_sample_size |
|:--------------|----------:|-----------:|-----------------:|-----------:|-------------:|---------------------:|----------------------:|------------------:|-----------------:|------------------:|----------------:|-----------------:|----------------------------------:|-------------------------------------------:|---------------------------------------:|----------------------------------:|---------------------------:|
| human         |       297 |       2494 |            32188 | 0.0434551  |          263 |            0.105453  |               22.1863 |          12.9062  |         73.7824  |          4.6217   |       0.666036  |       0.0450143  |                      -0.000121416 |                                0.00392301  |                            3.34311e-05 |                       7.40001e-05 |                       4096 |
| v3_1_B        |       297 |      12936 |            17582 | 0.00457627 |        10984 |            0.849103  |              248.407  |           1.35915 |          2.56293 |          0.217921 |       0.0474424 |       0.00393969 |                       1.10987e-06 |                                4.22829e-05 |                           -1.10245e-06 |                       0           |                       4096 |
| v5_nli        |       297 |      10921 |            15735 | 0.00485119 |         8947 |            0.819247  |              240.89   |           1.4408  |          2.70743 |          0.238522 |       0.0553291 |       0.00476137 |                       2.3858e-06  |                                4.68525e-05 |                            2.23458e-06 |                       0           |                       4096 |
| v6_k10        |       297 |      11675 |            58678 | 0.0169224  |         4117 |            0.352634  |               54.4544 |           5.02595 |         78.7018  |          3.19631  |       0.395828  |       0.0169337  |                       6.35559e-05 |                                0.000551477 |                           -7.59013e-06 |                       5.75556e-06 |                       4096 |
| v6_k10_random |       297 |      11681 |            58678 | 0.0169137  |         4170 |            0.35699   |               57.4905 |           5.02337 |         77.2271  |          3.34666  |       0.38783   |       0.0177162  |                       0.000103483 |                                0.000594599 |                            2.47876e-05 |                       3.28889e-06 |                       4096 |
| nova          |       297 |       7049 |           216233 | 0.103285   |          697 |            0.0988793 |               26.1806 |          30.6757  |        397.852   |        201.398    |       0.541129  |       0.277217   |                       0.000583099 |                                0.00615854  |                            0.000401593 |                       0.00131524  |                       4096 |
