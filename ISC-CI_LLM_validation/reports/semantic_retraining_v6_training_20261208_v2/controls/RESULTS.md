# Luna ISC Control Learning: Experiments 2 and 3

Literal released control-learning implementation: all-network updates, not a task-only frozen architecture.
Original stimuli, .975 distractor, full-output BCE, five adaptation epochs; Experiment 3 stops at .18 size MAE with a 200-epoch safety guard.
Capped fits remain marked nonconverged and are descriptive only. Four independent semantic seeds per condition; 71 noisy repeats per fit are not independent models.

## Human Agreement

Correlations use the original eight blocked/interleaved x size-match x category-match cells. Human log RT uses correct trials only; human error uses all retained non-random trials.
Intervals resample human participants and semantic seeds independently, not eight factorial cells. Scale-mapping error is leave-one-cell-out, never resubstitution.
Original repeated-measures ANOVAs are saved separately for each semantic seed; their 71 noise draws describe simulated output variability, not semantic-model replication.
Noise is sampled only for scored size outputs with the same marginal law as original full-width output noise. Exact historical RNG trajectories are not claimed.

| Condition | Converged seeds | RT Pearson [95% CI] | Error Pearson [95% CI] |
|---|---:|---:|---:|
| v5_nli | 4/4 | 0.539 [0.416, 0.642] | 0.992 [0.896, 0.993] |
| v6_k10 | 4/4 | 0.577 [0.486, 0.662] | 0.987 [0.917, 0.991] |
| v6_k10_random | 4/4 | 0.579 [0.481, 0.672] | 0.990 [0.925, 0.993] |
| human40 | 4/4 | 0.578 [0.474, 0.670] | 0.991 [0.927, 0.993] |
| released | 4/4 | 0.595 [0.499, 0.681] | 0.989 [0.927, 0.991] |

## Scope and Limitations

Experiment 2 RoundThings human embeddings concern a different object inventory. Original size-vector split-half cosine distances are reported separately; no invented item correspondences or cross-inventory correlation.
Human condition-profile split-half reliability is supplied, not a universal item-level noise ceiling. The original RoundThings domain AUC is explicitly in-sample, not a predictive validation result.
Interference figures standardize effects by each profile standard deviation because model MAE and human log RT are not the same physical scale; raw original effects remain in the tables.
The released all-network transfer and partial task-bias assignment are retained consistently. Corrected frozen-control experiments are not mixed with these primary results.
V4 here is source-only applicability pruning, not full atomic completion. Both frozen thresholds are retained; no human results tune feature judgments or training.
No additional semantic pretraining, labels, paid calls, or ISC-CI experiments were performed.
