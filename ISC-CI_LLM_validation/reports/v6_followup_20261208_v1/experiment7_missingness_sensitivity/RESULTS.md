# Pilot Unknown-Outcome Sensitivity

| neighborhood   |   known_positive_recall |   all_unknown_outcomes_lower |   all_unknown_outcomes_upper |   weighted_known_positives |   weighted_unresolved_inside |   weighted_unresolved_outside |
|:---------------|------------------------:|-----------------------------:|-----------------------------:|---------------------------:|-----------------------------:|------------------------------:|
| k10            |                0.135526 |                    0.0969886 |                     0.167554 |                     441624 |                      16991.4 |                        175475 |
| k20            |                0.218365 |                    0.161326  |                     0.277772 |                     441624 |                      36325.6 |                        156141 |

Known-positive recall is conditional on explicit positive responses, not verified total recall. Worst-case bounds allow every uncertain/missing outcome to take either binary value; these are outcome-sensitivity bounds, not sampling confidence intervals. The separate stratified feature-cluster intervals address sampling conditional on known judgments. Neither analysis supplies independent human ground truth. Six failed batches/300 cells remain missing after bounded network attempts; no extra requests, matrix edits or model fits.
