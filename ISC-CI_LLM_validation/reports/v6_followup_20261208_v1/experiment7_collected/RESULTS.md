# Feature-first100 pilot

{
  "budget": {
    "accounted_usd": 0.764302,
    "remaining_usd": 9.235698,
    "requests": 1175,
    "reserved_usd": 0.028932,
    "run_cap_usd": 10.0,
    "settled_usd": 0.73537,
    "states": {
      "abandoned_reserved": 16,
      "complete": 1159
    }
  },
  "complete": false,
  "completed_batches": 742,
  "expected_batches": 748,
  "known_associations": 34700,
  "main_associations": 35000,
  "matrices_unchanged": true,
  "no_training": true,
  "status_counts": {
    "missing": 300,
    "negative": 28380,
    "positive": 4630,
    "uncertain": 1690
  }
}

| region        | same_source_category   |   cells |   explicit_binary |   positives |   uncertain |   missing |   weighted_positive_total |   weighted_binary_yield |
|:--------------|:-----------------------|--------:|------------------:|------------:|------------:|----------:|--------------------------:|------------------------:|
| k10           | False                  |      10 |                 9 |           2 |           0 |         1 |                    19.2   |               0.024607  |
| k10           | True                   |    2419 |              2198 |        1224 |         169 |        52 |                 44080.9   |               0.353782  |
| k20_minus_k10 | False                  |     157 |               131 |          36 |          26 |         0 |                   957.033 |               0.216556  |
| k20_minus_k10 | True                   |    1053 |               911 |         373 |         114 |        28 |                 35626.7   |               0.277778  |
| outside_k20   | False                  |   30356 |             28838 |        2324 |        1325 |       193 |                318592     |               0.0813167 |
| outside_k20   | True                   |     444 |               395 |         154 |          33 |        16 |                 26597.2   |               0.411883  |
| source        | True                   |     561 |               528 |         517 |          23 |        10 |                 15751.5   |               0.913602  |

| neighborhood   |   weighted_feature_first_positive_recall | denominator_excludes_uncertain_and_missing   | source_assignments_included   |
|:---------------|-----------------------------------------:|:---------------------------------------------|:------------------------------|
| k10            |                                 0.135526 | True                                         | True                          |
| k20            |                                 0.218365 | True                                         | True                          |

These are feature-first proxy judgments, not independent human ground truth. Uncertain/missing cells are explicit, not negatives. K10/K20 recall is relative to this frozen stratified feature sample and prompting protocol. No original semantic matrix changed or cognitive models retrained from these labels. Batch/order agreement, prompt-direction overlap, weighted region yields and feature-cluster intervals are separate outputs. No further collection authorized by unused balance.
