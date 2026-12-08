# Thematic diagnostics

| condition              |   agreement |   argument2_rate |   mean_margin |   human_argument2_rate |
|:-----------------------|------------:|-----------------:|--------------:|-----------------------:|
| historical_human_min4  |    0.655172 |         0.646552 |      0.719847 |               0.982759 |
| original_reconstructed |    0.862069 |         0.853448 |      1.70545  |               0.982759 |
| released               |    0.913793 |         0.913793 |      1.76743  |               0.982759 |
| v5_nli_min4            |    0.633621 |         0.642241 |      1.04559  |               0.982759 |
| v6_k10_min4            |    0.193966 |         0.202586 |     -2.56333  |               0.982759 |
| v6_k10_random_min4     |    0.262931 |         0.25431  |     -2.09474  |               0.982759 |

Native argument-score parity passed within 1e-5 for all V5/V6/random items and seeds. Argument representations are compared only within a model, never by averaging hidden coordinates across networks. New-association tables include all connecting descriptions and retained-context flags. Five provisional groups are fixed unions of automated task IDs, not independent thematic ground truth. Category residual covariance is descriptive, not causal conditional independence.

Leading hypotheses to test with the frozen crosses: (1) changed context-feature distribution or sampling, (2) encoder/context interaction, (3) encoder alone. Raw overlap and a preference shift cannot establish reduced thematic sensitivity; contrast item-specific changes, conclusion relations, and the randomized null. The future crossed experiment, rather than these observational diagnostics, localizes the stage.
