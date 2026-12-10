# Theoretical Synthesis

## What This Stage Adds

A feature matrix does not uniquely specify positive support experience. The same
matrix combined with different context priors, effective support probabilities or
query selection gives different optimal predictions. Size effects are therefore
computational consequences of a defined environment, not a free parameter fitted
to humans. Duplicate labels change hypothesis mass even when membership groups
are identical. The actual code's exhaustive queries make unlabelled episode-wide
object co-presence trivial; roles and targets, not presence alone, carry structure.

## Evidence For and Against the Accounts

The numerical decomposition in Experiment2.3 compares environmental effects under
both mechanisms on identical defined items. Similar directions are consistent with
an environmental pathway; different magnitudes or reversals leave a role for
learning/inference interactions. Neither pattern constitutes causal mediation.
Context KL/excess membership loss localize failure to match the identity-observing
training optimum, but cannot distinguish semantic compression from the shared
network's inference bottleneck. Good training-distribution inference does not
guarantee better human prediction.

No-compatible-feature cases test a meaningful generalization boundary, but exact
coverage is not a performance score. Unsupported three-shot trials and strict
manuscript singleton inputs are different issues and must not be combined with
semantic incompatibility. Noisy likelihood is an explicitly different environment,
not a hidden fallback. Available-item rankings and shared-item comparisons answer
different questions; the latter control item composition, while the former report
the full operational coverage of each mechanism.

## Consequences for Semantic Cognition

The evidence constrains a simple geometry-sufficiency account: raw geometry,
size-weighted support relationships, and a learned context-based readout are not
interchangeable. The strongest subsequent tests hold two of those fixed while
manipulating the third. The present findings do not establish a universal optimal
prior, an architecture improvement, or a uniquely causal percentage of a gap.
This stage stops after1.2/2.3, without interventions, training or new responses.

## Quantitative Localization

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

The V6/random gap is already largely present under exact inference, supporting an environmental prediction pathway without assigning a causal fraction. The original/unified human similarity contrast reverses between mechanisms, and full-domain NOVA expansion has opposite exact and neural point directions. These observations weaken a universal environmental sufficiency account. The fixed-context encoder-only NOVA comparison has exactly zero environmental effect, whereas the matched-vocabulary encoder control changes neural predictions in the opposite induction direction from unrestricted-vocabulary encoder expansion. Representation accessibility, optimization and the coupled inference/readout remain alternatives; the available checkpoints do not uniquely separate them.
