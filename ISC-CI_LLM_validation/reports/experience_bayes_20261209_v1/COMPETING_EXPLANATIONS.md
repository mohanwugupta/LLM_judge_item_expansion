# Competing Explanations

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

Environmental: matched exact/neural effects support it; mismatch weakens sufficiency. Learning limitation: positive exact-minus-neural human and training-risk contrasts support it; neural advantages contradict a universal limitation. Learned generalization: neural performance on zero-compatible sets supports it only after separating support-size OOD and item coverage; failure there weakens it. Interaction: heterogeneous mechanism gaps support it; matched differences throughout weaken a strong interaction claim.

Remaining confounds include duplicated hypotheses, incomplete original category metadata, task logit clipping, semantic-embedding aliasing, context inventory/exposure and historical training architecture constraints. All primary/negative results and shared-defined intervals are retained.
