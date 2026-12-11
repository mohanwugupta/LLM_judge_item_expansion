# Hybrid Iscci Evaluation

Immediate question: Which independent modifications can be combined?

Higher-level purpose: Improve ISC-CI without a large architecture search.

Competing explanations: information accessibility, computational application, distributed generalization, reliability-sensitive integration, and support information versus capacity.

## Results And Interpretation

| environment    | component     |   difference |       ci_low |      ci_high | eligible   |
|:---------------|:--------------|-------------:|-------------:|-------------:|:-----------|
| human_original | Q1_explicit   | -0.0107415   | -0.0124485   | -0.00892452  | False      |
| human_original | I_adaptive    | -0.0115934   | -0.013534    | -0.00958088  | False      |
| human_original | P_cardinality | -0.000452602 | -0.00176682  |  0.000697352 | False      |
| human_original | P_product     | -9.70817e-05 | -0.00136886  |  0.00105834  | False      |
| human_unified  | Q1_explicit   | -0.00425824  | -0.00483818  | -0.0036972   | False      |
| human_unified  | I_adaptive    | -0.00443233  | -0.00501966  | -0.00389739  | False      |
| human_unified  | P_cardinality | -0.000260258 | -0.000723297 |  0.000202085 | False      |
| human_unified  | P_product     | -0.000566693 | -0.000878166 | -0.000297061 | False      |
| v6             | Q1_explicit   | -0.00468897  | -0.00646254  | -0.00326547  | False      |
| v6             | I_adaptive    | -0.00486252  | -0.00653214  | -0.00341693  | False      |
| v6             | P_cardinality | -0.000558875 | -0.00107242  | -0.000166282 | False      |
| v6             | P_product     | -0.000945558 | -0.00175025  | -0.00019507  | False      |

Eligibility requires the prespecified training-query improvement, paired human noninferiority and coverage. A failed/undefined gate is not a proof of inferiority. No component is adopted solely for improving a descriptive macro.

Combined H4 executed: False. The component gates did not justify a combined model; unsupported modifications were not stacked.

## Limitations

Noninferiority intervals may be wide; no equivalence follows from nonsignificance.

## Falsifiable Prediction

A component combination should preserve held-out qualitative phenomena, not just conventional similarity.

Machine-readable predictions, paired cluster/seed/draw intervals, multiplicity correction, coverage, original scoring checks and figure sources accompany this report. Human outcomes were not used to revise matrices, decoder regularization, gates or training settings.
