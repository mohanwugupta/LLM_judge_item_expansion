# NOVA Identity Sensitivity

{
  "exact_name_matches": 297,
  "strict_primary_objects": 277,
  "potentially_polysemous_exact_matches": 9,
  "unverified_original_identity_exact_matches": 12,
  "method": "Conservative metadata/declared-polysemy screen, not independent verified NOVA senses. No forced synonyms or row relabeling.",
  "example": "Original plane is a tool; NOVA plane includes aircraft-associated features such as AIRSHIP and TAKE TO AIRPORT. Identical strings do not certify the same intended object.",
  "interpretation": "Experiment2 original297-object outputs are NAME-MATCH sensitivity only. Prefer this stricter common-domain analysis, and retain residual uncertainty because NOVA provides no sense dictionary."
}

| condition     |   matched_objects |   human_rdm_spearman |   human_rdm_pearson |
|:--------------|------------------:|---------------------:|--------------------:|
| human         |               277 |             1        |            1        |
| v3_1_B        |               277 |             0.372068 |            0.60287  |
| v5_nli        |               277 |             0.383853 |            0.622576 |
| v6_k10        |               277 |             0.60899  |            0.925863 |
| v6_k10_random |               277 |             0.625107 |            0.92966  |
| nova          |               277 |             0.576787 |            0.715763 |

No previous report or scientific matrix overwritten; no training performed.
