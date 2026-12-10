# Experiment1.2 Results

## Question and Prediction

How do memberships and the sampler jointly induce experience? If margins alone suffice, the constrained V6/random environments should have indistinguishable experienced statistics. If support likelihood matters, uniform-compatible entropy should differ from sampler-correct entropy.

## Validated Common228 Results

```text
       source   N    F  effective_one_mass  actual_entropy_bits  uniform_entropy_bits  actual_query_entropy_bits  actual_information_gain_bits
    human_isc 228 1406              0.5000               5.7992                6.4675                     0.1605                        4.6582
           v5 228  364              0.5000               2.2754                2.5374                     0.0645                        6.2324
           v6 228 3758              0.5000               6.1096                6.7464                     0.1024                        5.7662
    random_v6 228 3758              0.5000               6.0227                6.6997                     0.1073                        5.8531
      nova277 228 4872              0.5000               7.4492                8.8672                     0.4888                        4.8011
      nova787 228 4872              0.5000               7.4492                8.8672                     0.4888                        4.8011
human_context 228  325              0.5000               3.3538                4.3692                     0.2444                        4.9905
```

Exact matrices, contexts, priors and exposures accompany each actual inventory. Entropy/information expectations use128actual-sampler episodes, not an exact enumeration of all natural support sets; Monte Carlo SEs and paired weighting intervals are supplied. Full domains and projected common228 posteriors remain separate.

Sampler correction reduces ambiguity but does not remove the NOVA/V6 ordering: posterior context entropy is 7.449 versus 6.110bits, and query uncertainty is 0.489 versus 0.102bits. Original human contexts have fewer posterior label hypotheses (3.354bits versus 5.799bits for unified semantic features), yet greater query uncertainty (0.244 versus 0.160bits). Thus neither lower context entropy nor lower query uncertainty is by itself a demonstrated explanation of human prediction. Inventory size, prior entropy and duplicate groups must accompany these descriptors.

## What Experience Means Here

Every real object is presented exactly once per episode across support and exhaustive queries. Unlabeled whole-episode co-occurrence therefore cannot explain model differences. Positive support co-occurrence, membership labels, context priors and unequal support/query loss weights can differ substantially. Hypothetical three-positive draws are not actual three-shot training episodes.

```text
                            comparison                metric  rank_correlation  mean_absolute_change   total_a   total_b
               V6 versus randomized V6            raw_cosine            0.9004                0.0132 1712.6620 1708.4577
               V6 versus randomized V6  ordered_support_pair            0.8088                0.0000    0.2500    0.2500
               V6 versus randomized V6 positive_comembership            0.9026                0.0005   71.3113   71.3113
Unified versus original human contexts            raw_cosine            0.7971                0.0956 3194.6549 5176.9248
Unified versus original human contexts  ordered_support_pair            0.7156                0.0000    0.1516    0.1583
Unified versus original human contexts positive_comembership            0.8055                0.0078  206.9863  372.9506
                        NOVA versus V6            raw_cosine            0.6917                0.2532 8157.4271 1712.6620
                        NOVA versus V6  ordered_support_pair            0.5776                0.0000    0.2500    0.2500
                        NOVA versus V6 positive_comembership            0.6375                0.0405 1118.8828   71.3113
          Expanded versus matched NOVA            raw_cosine            1.0000                0.0000 8157.4271 8157.4271
          Expanded versus matched NOVA  ordered_support_pair            1.0000                0.0000    0.2500    0.2500
          Expanded versus matched NOVA positive_comembership            1.0000                0.0000 1118.8828 1118.8828
```

These findings identify candidate environmental pathways, not their causal contribution to human prediction. Inventory size/exposure, semantic validity and learning constraints remain alternatives. NOVA expansion can change size-weighted support likelihoods among old objects despite unchanged restricted raw memberships. The next decisive comparison fixes the context inventory and varies only validated experience statistics; it is proposed, not run.
