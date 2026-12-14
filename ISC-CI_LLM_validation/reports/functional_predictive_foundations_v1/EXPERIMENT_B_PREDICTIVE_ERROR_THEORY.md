# Predictive Error Theory

Reference 1cf236d8f3b02710b29d891a09b840e0de352468. [Frozen configuration](../../configs/functional_predictive_foundations.json). Historical artifacts unchanged; four paired neural seeds are not four environments. No paid calls, new labels, human responses or encoder/context training.

Exact decomposition is retrospective: a=(p-p*)X, b=p(Z-X), squared error=a²+b²+2ab. Train-only predictors T0--T4 separate global error, marginal bias, relevance, conditional rank8 covariance and context/error cross moments. Four entropy bins weight training-query availability. Low-rank shrinkage is .5; no full feature covariance is estimated. These approximations can fail; identities do not imply their prospective accuracy.

[Risk metrics](B/predictive_metrics.csv); [paired improvements](B/paired_predictive_improvement.csv); [frozen predictions versus observations](B/predicted_versus_observed.csv.gz).

| environment   | theory   |   relative_rmse_improvement |    ci_low |   ci_high |   holm_p |
|:--------------|:---------|----------------------------:|----------:|----------:|---------:|
| human_unified | T1       |                   0.112873  | -0.563022 |  0.457576 | 1        |
| human_unified | T2       |                   0.102491  | -0.603482 |  0.475635 | 1        |
| human_unified | T3       |                   0.0975349 | -0.605394 |  0.474256 | 1        |
| human_unified | T4       |                   0.0949888 | -0.608303 |  0.473877 | 1        |
| v6            | T1       |                   0.272643  |  0.189814 |  0.362071 | 0.031984 |
| v6            | T2       |                   0.287537  |  0.19968  |  0.380744 | 0.031984 |
| v6            | T3       |                   0.287409  |  0.199891 |  0.380855 | 0.031984 |
| v6            | T4       |                   0.287057  |  0.199731 |  0.380494 | 0.031984 |

The meaningful gain gate is>=5% relative RMSE reduction with paired intervals excluding0 in both primary environments, not selection of a best human score. Empirical ridge predicts corrected, recalibrated and learned risks; it is not an exact theory of learned compensation. All actual representations are held out from response fitting, simultaneously stronger than training on all-but-one actual representation; previously examined representations remain retrospective transfer. Leave-noise-family/level/environment-out and independent-draw/heldout-query tests are retained. Extrapolating descriptors are flagged. E1--E5 match global FP/FN counts; E4/E5 exactly preserve featurewise margins. Other prevalence residuals limit unique causal attribution. M5 membership and source-process oracles are privileged; marginal corrections are not joint Bayes-optimal under correlated errors.
