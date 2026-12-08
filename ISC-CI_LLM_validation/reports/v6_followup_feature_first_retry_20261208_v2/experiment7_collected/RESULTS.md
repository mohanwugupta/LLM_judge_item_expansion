# Feature-first100 pilot

{
  "additional_requests": 6,
  "budget": {
    "accounted_usd": 0.7683235,
    "remaining_usd": 9.2316765,
    "requests": 1181,
    "reserved_usd": 0.028932,
    "run_cap_usd": 10.0,
    "settled_usd": 0.7393915,
    "states": {
      "abandoned_reserved": 16,
      "complete": 1165
    }
  },
  "complete": true,
  "known_associations": 35000,
  "main_associations": 35000,
  "matrices_unchanged": true,
  "no_training": true,
  "original_exports_preserved": true,
  "recovered_cells": 300,
  "status_counts": {
    "negative": 28575,
    "positive": 4710,
    "uncertain": 1715
  }
}

| region        | same_source_category   |   cells |   explicit_binary |   positives |   uncertain |   missing |   weighted_positive_total |   weighted_binary_yield |
|:--------------|:-----------------------|--------:|------------------:|------------:|------------:|----------:|--------------------------:|------------------------:|
| k10           | False                  |      10 |                10 |           2 |           0 |         0 |                    19.2   |               0.024565  |
| k10           | True                   |    2419 |              2241 |        1247 |         178 |         0 |                 44111.6   |               0.353865  |
| k20_minus_k10 | False                  |     157 |               131 |          36 |          26 |         0 |                   957.033 |               0.216556  |
| k20_minus_k10 | True                   |    1053 |               938 |         380 |         115 |         0 |                 35636.1   |               0.277772  |
| outside_k20   | False                  |   30356 |             29019 |        2361 |        1337 |         0 |                318641     |               0.0813243 |
| outside_k20   | True                   |     444 |               410 |         159 |          34 |         0 |                 26603.9   |               0.411859  |
| source        | True                   |     561 |               536 |         525 |          25 |         0 |                 15762.2   |               0.913655  |

| neighborhood   |   weighted_feature_first_positive_recall | denominator_excludes_uncertain_and_missing   | source_assignments_included   |
|:---------------|-----------------------------------------:|:---------------------------------------------|:------------------------------|
| k10            |                                 0.135587 | True                                         | True                          |
| k20            |                                 0.218427 | True                                         | True                          |

These are feature-first proxy judgments, not independent human ground truth. Uncertain/missing cells are explicit, not negatives. K10/K20 recall is relative to this frozen stratified feature sample and prompting protocol. No original semantic matrix changed or cognitive models retrained from these labels. Batch/order agreement, prompt-direction overlap, weighted region yields and feature-cluster intervals are separate outputs. No further collection authorized by unused balance.
