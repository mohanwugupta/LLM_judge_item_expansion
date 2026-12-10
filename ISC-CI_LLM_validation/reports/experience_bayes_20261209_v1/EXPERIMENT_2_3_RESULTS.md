# Experiment2.3 Results

## Question and Competing Predictions

Does exact inference reproduce the environmental effects observed under neural inference? Environmental, learning-limitation, learned-generalization and interaction accounts make different predictions. Bayes-optimal training risk is not necessarily optimal human prediction.

## Shared-Defined Behavioral Gap Decomposition

```text
                                            comparison       task  exact_environment_difference  neural_environment_difference  difference_between_mechanisms
                          Expanded versus matched NOVA  induction                        0.0000                        -0.0633                         0.0633
                          Expanded versus matched NOVA similarity                        0.0000                        -0.0063                         0.0063
              Full NOVA787 versus NOVA277 environments  induction                        0.0705                        -0.0288                         0.0992
              Full NOVA787 versus NOVA277 environments similarity                        0.0094                        -0.0180                         0.0274
               Full787objects with fixed277context IDs  induction                        0.0461                        -0.0033                         0.0494
               Full787objects with fixed277context IDs similarity                        0.0083                        -0.0104                         0.0187
Matched-vocabulary encoder expansion, fixed277contexts  induction                        0.0000                         0.0649                        -0.0649
Matched-vocabulary encoder expansion, fixed277contexts similarity                        0.0000                         0.0112                        -0.0112
                                        NOVA versus V6  induction                       -0.1965                        -0.0427                        -0.1538
                                        NOVA versus V6 similarity                       -0.0730                        -0.0344                        -0.0386
                Unified versus original human contexts  induction                       -0.0874                        -0.0159                        -0.0715
                Unified versus original human contexts similarity                        0.1096                        -0.0514                         0.1610
                               V6 versus randomized V6  induction                        0.2497                         0.2282                         0.0215
                               V6 versus randomized V6 similarity                        0.1938                         0.2065                        -0.0127
```

These are descriptive equal-dataset averages on shared-defined items. Per-dataset paired95% item/seed intervals are in behavior_gap_decomposition.csv; no macro significance or unique causal percentage is claimed. Exact mechanisms are deterministic, not four network seeds. Full behavior_coverage.csv retains every original dataset, including undefined or incompatible cases.

## What the Contrasts Show

**V6 versus randomized V6:** exact inference reproduces the direction and approximate average size of both observed gaps: similarity differences +0.194 exact versus +0.207 neural, induction +0.250 versus +0.228. This supports an environmental account within the constructed context system: meaningful applicability affects predictions even without learned inference. It is not an equivalence test, a causal percentage, or evidence that the two matrices have identical geometry.

**Original versus unified human contexts:** the similarity effect reverses across mechanisms (+0.110 exact versus -0.051 neural). Induction differences are -0.087 and -0.016. The unified inventory is therefore not simply devoid of useful similarity knowledge. Context competition, fixed training exposure and the learned representation/readout remain competing explanations. The comparison does not isolate any one of them.

**NOVA versus V6:** exact inference predicts lower similarity and induction agreement (-0.073, -0.197); learned effects are -0.034, -0.043. The smaller neural induction cost is consistent with a useful distributed bias compensating for the explicit-context environment, not a universal learning failure. Per-dataset intervals still determine the strength of individual comparisons.

**Full-domain NOVA expansion:** exact changes are +0.009 similarity and +0.070 induction, whereas learned changes are -0.018 and -0.029. The opposite point directions implicate an environment-by-learning/inference interaction, rather than a simple loss of raw semantic information. The encoder-only restricted-context control has an exactly zero Bayesian effect; matched-vocabulary and locked-context controls are reported separately. Opposite descriptive signs alone are not a significance test.

The label "Expanded versus matched NOVA" in the tables denotes the encoder-only restricted-context control, NOT the full787-object generative environment. The full-domain comparison above is the primary environmental expansion contrast.

## Frozen Neural Inference

```text
                                                         condition  context_kl  query_brier_excess  query_logloss_excess
                                             historical_human_min1      0.3090              0.0078                0.0357
                                             historical_human_min4      0.4098              0.0126                0.0542
                 human277_expanded277_locked_to_restricted228_min1      0.3765              0.0063                0.0258
                 human277_expanded277_locked_to_restricted228_min4      0.4834              0.0079                0.0353
                                         human277_expanded277_min1      0.4090              0.0047                0.0208
                                         human277_expanded277_min4      0.4892              0.0070                0.0305
                                       human277_restricted228_min1      0.3526              0.0060                0.0250
                                       human277_restricted228_min4      0.3489              0.0046                0.0206
                 human350_expanded350_locked_to_restricted293_min1      0.4394              0.0065                0.0298
                 human350_expanded350_locked_to_restricted293_min4      0.4652              0.0065                0.0284
                                         human350_expanded350_min1      0.4707              0.0062                0.0263
                                         human350_expanded350_min4      0.4553              0.0052                0.0228
                                       human350_restricted293_min1      0.4435              0.0074                0.0325
                                       human350_restricted293_min4      0.4353              0.0074                0.0302
                  nova277_expanded277_locked_to_restricted228_min1      1.0860              0.0115                0.0415
                  nova277_expanded277_locked_to_restricted228_min4      1.1929              0.0158                0.0482
                                          nova277_expanded277_min1      1.0954              0.0147                0.0486
                                          nova277_expanded277_min4      1.1587              0.0113                0.0390
                                        nova277_restricted228_min1      0.9297              0.0102                0.0389
                                        nova277_restricted228_min4      1.0344              0.0121                0.0396
                nova787_expanded787_locked_to_intersection277_min1      1.8192              0.0162                0.0611
                nova787_expanded787_locked_to_intersection277_min4      1.8198              0.0141                0.0521
                  nova787_expanded787_locked_to_restricted228_min1      1.7935              0.0196                0.0675
                  nova787_expanded787_locked_to_restricted228_min4      1.5398              0.0147                0.0505
                                          nova787_expanded787_min1      1.4580              0.0153                0.0537
                                          nova787_expanded787_min4      1.8385              0.0148                0.0577
                                      nova787_intersection277_min1      1.1293              0.0143                0.0482
                                      nova787_intersection277_min4      1.2177              0.0118                0.0410
nova787_matched_vocab_intersection277_locked_to_restricted228_min1      1.1532              0.0123                0.0438
nova787_matched_vocab_intersection277_locked_to_restricted228_min4      1.2982              0.0173                0.0530
                        nova787_matched_vocab_intersection277_min1      1.1570              0.0156                0.0512
                        nova787_matched_vocab_intersection277_min4      1.2520              0.0125                0.0424
                          nova787_matched_vocab_restricted228_min1      1.0307              0.0122                0.0448
                          nova787_matched_vocab_restricted228_min4      1.1674              0.0152                0.0474
                                        nova787_restricted228_min1      1.0069              0.0131                0.0448
                                        nova787_restricted228_min4      1.1475              0.0145                0.0455
                           nova787_verified_aux_restricted228_min1      1.0007              0.0121                0.0434
                           nova787_verified_aux_restricted228_min4      1.1412              0.0145                0.0460
                                            original_reconstructed      0.4224              0.0132                0.0544
                random277_expanded277_locked_to_restricted228_min1      0.5658              0.0026                0.0136
                random277_expanded277_locked_to_restricted228_min4      0.5831              0.0050                0.0215
                                        random277_expanded277_min1      0.5566              0.0025                0.0126
                                        random277_expanded277_min4      0.6219              0.0050                0.0217
                                      random277_restricted228_min1      0.5358              0.0033                0.0157
                                      random277_restricted228_min4      0.6030              0.0055                0.0247
                                                          released      0.4151              0.0143                0.0572
                    v5277_expanded277_locked_to_restricted228_min1      0.2480              0.0013                0.0070
                    v5277_expanded277_locked_to_restricted228_min4      0.1782              0.0101                0.0438
                                            v5277_expanded277_min1      0.2943              0.0012                0.0076
                                            v5277_expanded277_min4      0.2044              0.0079                0.0387
                                          v5277_restricted228_min1      0.2248              0.0007                0.0052
                                          v5277_restricted228_min4      0.1861              0.0085                0.0412
                    v6277_expanded277_locked_to_restricted228_min1      0.5441              0.0028                0.0136
                    v6277_expanded277_locked_to_restricted228_min4      0.4901              0.0041                0.0190
                                            v6277_expanded277_min1      0.4700              0.0017                0.0105
                                            v6277_expanded277_min4      0.5610              0.0045                0.0205
                                          v6277_restricted228_min1      0.4886              0.0029                0.0150
                                          v6277_restricted228_min4      0.5708              0.0064                0.0275
                    v6350_expanded350_locked_to_restricted293_min1      0.5037              0.0020                0.0113
                    v6350_expanded350_locked_to_restricted293_min4      0.6849              0.0060                0.0269
                                            v6350_expanded350_min1      0.5658              0.0025                0.0135
                                            v6350_expanded350_min4      0.7234              0.0048                0.0219
                                          v6350_restricted293_min1      0.4657              0.0019                0.0116
                                          v6350_restricted293_min4      0.6189              0.0058                0.0255
```

Context KL is in nats; Brier and logloss excess compare real nonsupport queries with the exact posterior target, not with human judgments. Every registered checkpoint is probed against its ACTUAL matrix, not a projected surrogate. Context-label identities/order and duplicate groups remain intact. Uniform-common OOD probes, category/prevalence/redundancy/query strata and calibration are reported separately. No hidden-unit coordinates are aligned.

## Coverage and Comparison Rules

Manuscript inference has fixed two-shot support, so singleton similarities are unsupported rather than silently extended. Three-premise exact actual-sampler inference is also unsupported. Zero shared hypotheses are distinct from unsupported support size. Noisy epsilon=.01 sensitivity is prespecified and not fit to behavior. Manuscript loss-optimal queries differ from theoretical membership because balanced query selection is informative. Padding and queries inside support are treated separately.

Raw union-feature cosine and inverse-prevalence overlap are named static diagnostics. Centroid cosine is the original summed-premise overlap. Tversky and SCM use the released functions where their taxonomy/support requirements permit; static context-LCA extensions are not invented. No new PCA+CI model was trained. Qualitative phenomena remain separate from observed human tasks. Constant argument2 baselines and continuous preference correlations prevent interpreting directional preference alone as thematic sensitivity.

## Interpretation Boundary

A positive exact-minus-neural shared-item contrast supports a predictive learning limitation for that condition/task; a negative contrast supports a useful learned inductive bias or generalization, not proof of information absent from explicit contexts. Mechanism-dependent environmental effects favor interaction over a single geometry explanation, but do not identify representation learning versus context inference. Inspect item coverage and intervals before using either interpretation. The next controlled comparison should fix memberships/context inventory and isolate inference or episode exposure, not tune priors on humans.
