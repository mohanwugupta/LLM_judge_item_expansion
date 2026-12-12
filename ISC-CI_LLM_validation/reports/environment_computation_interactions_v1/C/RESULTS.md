# Environment by Mechanism Results

The design was frozen before these human outcomes were read. Historical inputs and results remain unchanged.

The minimal extension has 84 new CI fits and 12 reused cells; no new ISC training. The forecast is 9.706 CPU-hours (2x timing allowance; evaluation time excluded) and 4.481 GB including fit/evaluation storage allowances. These are shares of the study-wide ceilings.

Completed direct-contrast rows: 2210. Unavailable contrast/metric rows: 32. An unavailable row is not evidence of a null interaction. SVD ISC-only and combined interventions are prespecified deferrals, not failures.

## Direct Behavioral Interactions

Estimate = (null_other - B0_other) - (null_native - B0_native), using the original paper statistic. Positive values mean a more positive environmental effect for the named mechanism, not necessarily better human prediction. Rows are in prespecified family/mechanism/task order, not selected by effect or significance.

| family   | mechanism      | task            | dataset          |    estimate |       ci_low |      ci_high |   shared_items |   finite_replicates |   requested_replicates |
|:---------|:---------------|:----------------|:-----------------|------------:|-------------:|-------------:|---------------:|--------------------:|-----------------------:|
| B1       | PCA64CI        | asymmetry       | asymmetry        |  0.0362319  | -0.171613    |  0.267884    |             34 |                2000 |                   2000 |
| B1       | PCA64CI        | context         | context          | -0.0192308  | -0.160256    |  0.095261    |             14 |                2000 |                   2000 |
| B1       | PCA64CI        | induction       | Bhatia - Exp 1   |  0.0159105  | -0.0283164   |  0.0620558   |            100 |                2000 |                   2000 |
| B1       | PCA64CI        | induction       | Bhatia - Exp 3   |  0.0731574  | -0.0142737   |  0.16044     |             72 |                2000 |                   2000 |
| B1       | PCA64CI        | induction       | Han - Exp 2      |  0.0293157  |  0.00517371  |  0.0558536   |            664 |                2000 |                   2000 |
| B1       | PCA64CI        | induction       | Osherson - Exp 4 | -0.0726757  | -0.254431    |  0.243974    |              6 |                1926 |                   2000 |
| B1       | PCA64CI        | induction       | Rips             |  0.0457699  | -0.0776725   |  0.138868    |             32 |                2000 |                   2000 |
| B1       | PCA64CI        | nonmonotonicity | nonmonotonicity  | -0.0128205  | -0.136258    |  0.108974    |             52 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Birds            |  0.0558712  |  0.0139057   |  0.0972643   |            378 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Clothing         |  0.00401212 | -0.0187769   |  0.0254452   |            253 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Fish             |  0.0227032  | -0.0165252   |  0.0641027   |            171 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Insects          |  0.0309864  |  0.00156179  |  0.0623042   |            210 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Mammals          |  0.0488957  |  0.0192619   |  0.0808678   |            351 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Reptiles         |  0.0229079  | -0.0232927   |  0.0708206   |            120 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Tools            | -0.0237382  | -0.074027    |  0.0265936   |            105 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Vehicles         |  0.0252885  |  0.0052484   |  0.0488766   |            276 |                2000 |                   2000 |
| B1       | PCA64CI        | similarity      | Weapons          |  0.0056398  | -0.0350813   |  0.0397104   |             45 |                2000 |                   2000 |
| B1       | PCA64CI        | thematic        | thematic         |  0.046748   | -0.0305386   |  0.132165    |             41 |                2000 |                   2000 |
| B1       | SVD64CI        | asymmetry       | asymmetry        |  0.076087   | -0.108375    |  0.270833    |             34 |                2000 |                   2000 |
| B1       | SVD64CI        | context         | context          | -0.0192308  | -0.160256    |  0.0892857   |             14 |                2000 |                   2000 |
| B1       | SVD64CI        | induction       | Bhatia - Exp 1   |  0.0185245  | -0.0268114   |  0.0661745   |            100 |                2000 |                   2000 |
| B1       | SVD64CI        | induction       | Bhatia - Exp 3   |  0.0666905  | -0.0384018   |  0.164257    |             72 |                2000 |                   2000 |
| B1       | SVD64CI        | induction       | Han - Exp 2      |  0.0249527  |  0.000317349 |  0.0531046   |            664 |                2000 |                   2000 |
| B1       | SVD64CI        | induction       | Osherson - Exp 4 | -0.0718044  | -0.303575    |  0.180554    |              6 |                1926 |                   2000 |
| B1       | SVD64CI        | induction       | Rips             |  0.035322   | -0.0747998   |  0.130817    |             32 |                2000 |                   2000 |
| B1       | SVD64CI        | nonmonotonicity | nonmonotonicity  |  0.00961538 | -0.107372    |  0.11222     |             52 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Birds            |  0.0543571  |  0.014358    |  0.0916331   |            378 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Clothing         |  0.00341447 | -0.0203624   |  0.0267133   |            253 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Fish             |  0.0286821  | -0.0136219   |  0.0743909   |            171 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Insects          |  0.0355104  |  0.0043884   |  0.0656798   |            210 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Mammals          |  0.0514402  |  0.0260566   |  0.0802918   |            351 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Reptiles         |  0.0280486  | -0.0196414   |  0.0770228   |            120 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Tools            | -0.0426204  | -0.0910132   |  0.00734304  |            105 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Vehicles         |  0.0234109  | -0.00178478  |  0.0494776   |            276 |                2000 |                   2000 |
| B1       | SVD64CI        | similarity      | Weapons          |  0.00889762 | -0.0296084   |  0.0405108   |             45 |                2000 |                   2000 |
| B1       | SVD64CI        | thematic        | thematic         |  0.00609756 | -0.0772358   |  0.0873984   |             41 |                2000 |                   2000 |
| B1       | explicit_ISC64 | asymmetry       | asymmetry        |  0.0253623  | -0.141054    |  0.216685    |             34 |                2000 |                   2000 |
| B1       | explicit_ISC64 | context         | context          | -0.025641   | -0.17263     |  0.0833333   |             14 |                2000 |                   2000 |
| B1       | explicit_ISC64 | induction       | Bhatia - Exp 1   | -0.0377425  | -0.0831603   |  0.00696927  |            100 |                2000 |                   2000 |
| B1       | explicit_ISC64 | induction       | Bhatia - Exp 3   | -0.0109452  | -0.134619    |  0.124917    |             72 |                2000 |                   2000 |
| B1       | explicit_ISC64 | induction       | Han - Exp 2      | -0.0608965  | -0.09528     | -0.0279452   |            664 |                2000 |                   2000 |
| B1       | explicit_ISC64 | induction       | Osherson - Exp 4 | -0.130579   | -0.5         |  0.215723    |              6 |                1926 |                   2000 |
| B1       | explicit_ISC64 | induction       | Rips             | -0.0119066  | -0.0995216   |  0.0929544   |             32 |                2000 |                   2000 |
| B1       | explicit_ISC64 | nonmonotonicity | nonmonotonicity  | -0.0128205  | -0.13141     |  0.102644    |             52 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Birds            | -0.135221   | -0.182567    | -0.0881186   |            378 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Clothing         | -0.0286616  | -0.0523959   | -0.0037504   |            253 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Fish             | -0.0814016  | -0.140986    | -0.0208066   |            171 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Insects          | -0.0656492  | -0.108092    | -0.0234102   |            210 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Mammals          | -0.0537212  | -0.0881367   | -0.0243141   |            351 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Reptiles         | -0.0769178  | -0.140983    | -0.00613463  |            120 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Tools            | -0.0216441  | -0.0760006   |  0.026647    |            105 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Vehicles         | -0.0438659  | -0.0810443   | -0.0103375   |            276 |                2000 |                   2000 |
| B1       | explicit_ISC64 | similarity      | Weapons          | -0.0437479  | -0.0940501   |  0.007324    |             45 |                2000 |                   2000 |
| B1       | explicit_ISC64 | thematic        | thematic         |  0.0101626  | -0.0792683   |  0.0915142   |             41 |                2000 |                   2000 |
| B2       | PCA64CI        | asymmetry       | asymmetry        |  0.0471014  | -0.170011    |  0.272016    |             34 |                2000 |                   2000 |
| B2       | PCA64CI        | context         | context          | -0.0320513  | -0.17263     |  0.0902778   |             14 |                2000 |                   2000 |
| B2       | PCA64CI        | induction       | Bhatia - Exp 1   |  0.0258351  | -0.0175312   |  0.0696556   |            100 |                2000 |                   2000 |
| B2       | PCA64CI        | induction       | Bhatia - Exp 3   |  0.0649477  | -0.019524    |  0.148822    |             72 |                2000 |                   2000 |
| B2       | PCA64CI        | induction       | Han - Exp 2      |  0.0258634  |  0.00726992  |  0.0448881   |            664 |                2000 |                   2000 |
| B2       | PCA64CI        | induction       | Osherson - Exp 4 | -0.0333449  | -0.230001    |  0.427533    |              6 |                1926 |                   2000 |
| B2       | PCA64CI        | induction       | Rips             |  0.0531355  | -0.0835742   |  0.136055    |             32 |                2000 |                   2000 |
| B2       | PCA64CI        | nonmonotonicity | nonmonotonicity  | -0.0160256  | -0.115385    |  0.105769    |             52 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Birds            |  0.0520426  |  0.0152491   |  0.0893645   |            378 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Clothing         |  0.00954189 | -0.0156471   |  0.031723    |            253 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Fish             |  0.0255242  | -0.005834    |  0.0613612   |            171 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Insects          |  0.0283146  | -0.00224945  |  0.0592256   |            210 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Mammals          |  0.037136   |  0.00928712  |  0.0661729   |            351 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Reptiles         |  0.0191988  | -0.0256858   |  0.0640879   |            120 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Tools            | -0.00530892 | -0.0540518   |  0.0427263   |            105 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Vehicles         |  0.0236665  | -0.00220407  |  0.0511157   |            276 |                2000 |                   2000 |
| B2       | PCA64CI        | similarity      | Weapons          | -0.00158606 | -0.033839    |  0.0318937   |             45 |                2000 |                   2000 |
| B2       | PCA64CI        | thematic        | thematic         |  0.0223577  | -0.0569106   |  0.103659    |             41 |                2000 |                   2000 |
| B2       | SVD64CI        | asymmetry       | asymmetry        |  0.0615942  | -0.113341    |  0.226682    |             34 |                2000 |                   2000 |
| B2       | SVD64CI        | context         | context          | -0.0448718  | -0.178571    |  0.0642361   |             14 |                2000 |                   2000 |
| B2       | SVD64CI        | induction       | Bhatia - Exp 1   |  0.0332719  | -0.00699745  |  0.0787096   |            100 |                2000 |                   2000 |
| B2       | SVD64CI        | induction       | Bhatia - Exp 3   |  0.076047   | -0.0231669   |  0.171176    |             72 |                2000 |                   2000 |
| B2       | SVD64CI        | induction       | Han - Exp 2      |  0.0230499  |  0.00172009  |  0.0457836   |            664 |                2000 |                   2000 |
| B2       | SVD64CI        | induction       | Osherson - Exp 4 | -0.0355998  | -0.215083    |  0.415043    |              6 |                1926 |                   2000 |
| B2       | SVD64CI        | induction       | Rips             |  0.0511676  | -0.0843133   |  0.140328    |             32 |                2000 |                   2000 |
| B2       | SVD64CI        | nonmonotonicity | nonmonotonicity  |  0.00480769 | -0.0913862   |  0.107372    |             52 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Birds            |  0.0499165  |  0.0178193   |  0.0814659   |            378 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Clothing         |  0.0116382  | -0.0123081   |  0.0347456   |            253 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Fish             |  0.0304629  | -0.00424352  |  0.0692377   |            171 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Insects          |  0.0352425  |  0.00400824  |  0.0662643   |            210 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Mammals          |  0.0414602  |  0.0159223   |  0.0697469   |            351 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Reptiles         |  0.022665   | -0.0308998   |  0.0718161   |            120 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Tools            | -0.00991959 | -0.0575322   |  0.0385979   |            105 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Vehicles         |  0.0280477  | -0.00441254  |  0.0581843   |            276 |                2000 |                   2000 |
| B2       | SVD64CI        | similarity      | Weapons          |  0.00416923 | -0.0299288   |  0.0385557   |             45 |                2000 |                   2000 |
| B2       | SVD64CI        | thematic        | thematic         |  0.00406504 | -0.0731707   |  0.0792683   |             41 |                2000 |                   2000 |
| B2       | explicit_ISC64 | asymmetry       | asymmetry        |  0.0144928  | -0.142857    |  0.183911    |             34 |                2000 |                   2000 |
| B2       | explicit_ISC64 | context         | context          | -0.0512821  | -0.202381    |  0.0576923   |             14 |                2000 |                   2000 |
| B2       | explicit_ISC64 | induction       | Bhatia - Exp 1   | -0.00837494 | -0.0594754   |  0.0399133   |            100 |                2000 |                   2000 |
| B2       | explicit_ISC64 | induction       | Bhatia - Exp 3   |  0.00123782 | -0.11097     |  0.105398    |             72 |                2000 |                   2000 |
| B2       | explicit_ISC64 | induction       | Han - Exp 2      | -0.0553077  | -0.0888326   | -0.0220606   |            664 |                2000 |                   2000 |
| B2       | explicit_ISC64 | induction       | Osherson - Exp 4 | -0.0939321  | -0.531293    |  0.275833    |              6 |                1926 |                   2000 |
| B2       | explicit_ISC64 | induction       | Rips             | -0.0640945  | -0.195104    |  0.0993587   |             32 |                2000 |                   2000 |
| B2       | explicit_ISC64 | nonmonotonicity | nonmonotonicity  |  0.0304487  | -0.0785256   |  0.134655    |             52 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Birds            | -0.135085   | -0.178687    | -0.0903972   |            378 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Clothing         | -0.024673   | -0.0494265   | -0.000554636 |            253 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Fish             | -0.0716294  | -0.13265     | -0.012834    |            171 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Insects          | -0.0586942  | -0.103308    | -0.0147443   |            210 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Mammals          | -0.0547309  | -0.0940307   | -0.021425    |            351 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Reptiles         | -0.0794684  | -0.138877    | -0.0126974   |            120 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Tools            | -0.0130955  | -0.0697447   |  0.0414034   |            105 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Vehicles         | -0.0495805  | -0.0848995   | -0.0143428   |            276 |                2000 |                   2000 |
| B2       | explicit_ISC64 | similarity      | Weapons          | -0.0158868  | -0.0589743   |  0.0355219   |             45 |                2000 |                   2000 |
| B2       | explicit_ISC64 | thematic        | thematic         |  0.0528455  | -0.0365854   |  0.148425    |             41 |                2000 |                   2000 |

Defined observed estimates: 2206 / 2210. Undefined observed estimates: 4. Undefined observed estimates have no inferential p-value or interval. Finite bootstrap denominators and maximum/shared-defined coverage remain in the CSV.

## Limitations and Pending Cells

| reason                                            |   rows |
|:--------------------------------------------------|-------:|
| One task/dataset per matched interaction required |     20 |
| Fewer than three shared-defined items             |     12 |

Untrained PCA/SVD cells block the corresponding stage/factorial conclusions. No interactions are inferred from differences in significance. Constant human responses, undefined exact supports, and incompatible static context effects can independently prevent inference. Aggregate rankings do not establish mechanism-specific dependencies.

## Figure 6 Inputs

`interaction_estimates.csv`: family, mechanism, stage, task, dataset, metric, estimate, ci_low, ci_high, shared_items, finite_replicates, requested_replicates, interaction_family, outcome. Use environment_x_mechanism rows for the primary interaction plot, faceted by task/dataset; do not average correlations across datasets.

`task_interactions.csv` contains direct task-moderation estimates and intervals. `coverage_observed.csv`, `coverage_audit.csv`, and `pending_contrasts.csv` distinguish maximum coverage, verified checkpoints, planned cells, and unavailable inferences. No plotting is performed by C.
