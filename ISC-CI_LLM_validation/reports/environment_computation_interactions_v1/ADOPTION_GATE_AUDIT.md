# Adoption-Gate Audit

0/12 environment/component combinations satisfy the frozen combined adoption gates. Failure to establish noninferiority can reflect deterioration, undefined outcomes, insufficient coverage, or inadequate precision; it does not by itself establish harm or equivalence.

| environment | component | difference | matrix_draws | model_seeds | episodes | undefined_observations | ci_low | ci_high | p_centered_bootstrap | requested_bootstrap_draws | valid_bootstrap_draws | invalid_bootstrap_draws | p_denominator | status | computational_improvement | behavioral_noninferiority | coverage_pass | eligible | failed_datasets | computational_gate_failure | behavioral_gate_failure | coverage_gate_failure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| human_original | Q1_explicit | -0.0107415 | 1 | 4 | 512 | 0 | -0.0124485 | -0.00892452 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Han - Exp 2", "induction/Osherson - Exp 4", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Birds", "similarity/Fish", "similarity/Mammals", "similarity/Tools", "similarity/Vehicles", "similarity/Weapons", "thematic/thematic"] | False | True | False |
| human_original | I_adaptive | -0.0115934 | 1 | 4 | 512 | 0 | -0.013534 | -0.00958088 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Han - Exp 2", "induction/Osherson - Exp 4", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Birds", "similarity/Fish", "similarity/Mammals", "similarity/Tools", "similarity/Vehicles", "similarity/Weapons", "thematic/thematic"] | False | True | False |
| human_original | P_cardinality | -0.000452602 | 1 | 4 | 512 | 0 | -0.00176682 | 0.000697352 | 0.471264 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Fish", "similarity/Mammals", "similarity/Reptiles", "similarity/Tools", "similarity/Weapons", "thematic/thematic"] | True | True | False |
| human_original | P_product | -9.70817e-05 | 1 | 4 | 512 | 0 | -0.00136886 | 0.00105834 | 0.872064 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Birds", "similarity/Fish", "similarity/Mammals", "similarity/Reptiles", "similarity/Tools", "similarity/Weapons", "thematic/thematic"] | True | True | False |
| human_unified | Q1_explicit | -0.00425824 | 1 | 4 | 512 | 0 | -0.00483818 | -0.0036972 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["context/context", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "nonmonotonicity/nonmonotonicity", "thematic/thematic"] | False | True | False |
| human_unified | I_adaptive | -0.00443233 | 1 | 4 | 512 | 0 | -0.00501966 | -0.00389739 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["context/context", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "nonmonotonicity/nonmonotonicity", "thematic/thematic"] | False | True | False |
| human_unified | P_cardinality | -0.000260258 | 1 | 4 | 512 | 0 | -0.000723297 | 0.000202085 | 0.262869 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "nonmonotonicity/nonmonotonicity", "similarity/Tools", "similarity/Weapons", "thematic/thematic"] | True | True | False |
| human_unified | P_product | -0.000566693 | 1 | 4 | 512 | 0 | -0.000878166 | -0.000297061 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Insects", "similarity/Reptiles", "similarity/Tools", "thematic/thematic"] | True | True | False |
| v6 | Q1_explicit | -0.00468897 | 1 | 4 | 512 | 0 | -0.00646254 | -0.00326547 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Osherson - Exp 4", "nonmonotonicity/nonmonotonicity", "thematic/thematic"] | False | True | False |
| v6 | I_adaptive | -0.00486252 | 1 | 4 | 512 | 0 | -0.00653214 | -0.00341693 | 0.00049975 | 2000 | 2000 | 0 | 2001 | defined | True | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "nonmonotonicity/nonmonotonicity", "thematic/thematic"] | False | True | False |
| v6 | P_cardinality | -0.000558875 | 1 | 4 | 512 | 0 | -0.00107242 | -0.000166282 | 0.0169915 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Reptiles", "similarity/Weapons", "thematic/thematic"] | True | True | False |
| v6 | P_product | -0.000945558 | 1 | 4 | 512 | 0 | -0.00175025 | -0.00019507 | 0.0124938 | 2000 | 2000 | 0 | 2001 | defined | False | False | True | False | ["asymmetry/asymmetry", "context/context", "induction/Bhatia - Exp 1", "induction/Bhatia - Exp 3", "induction/Rips", "nonmonotonicity/nonmonotonicity", "similarity/Weapons", "thematic/thematic"] | True | True | False |

## Outcome-Level Failure Decomposition

| environment | component | classification | outcome_tests |
| --- | --- | --- | --- |
| human_original | I_adaptive | inconclusive_precision | 27 |
| human_original | I_adaptive | noninferior | 7 |
| human_original | I_adaptive | reliable_deterioration | 2 |
| human_original | P_cardinality | inconclusive_precision | 25 |
| human_original | P_cardinality | noninferior | 10 |
| human_original | P_cardinality | reliable_deterioration | 1 |
| human_original | P_product | inconclusive_precision | 23 |
| human_original | P_product | noninferior | 12 |
| human_original | P_product | reliable_deterioration | 1 |
| human_original | Q1_explicit | inconclusive_precision | 27 |
| human_original | Q1_explicit | noninferior | 7 |
| human_original | Q1_explicit | reliable_deterioration | 2 |
| human_unified | I_adaptive | inconclusive_precision | 9 |
| human_unified | I_adaptive | noninferior | 26 |
| human_unified | I_adaptive | reliable_deterioration | 1 |
| human_unified | P_cardinality | inconclusive_precision | 17 |
| human_unified | P_cardinality | noninferior | 18 |
| human_unified | P_cardinality | reliable_deterioration | 1 |
| human_unified | P_product | inconclusive_precision | 19 |
| human_unified | P_product | noninferior | 16 |
| human_unified | P_product | reliable_deterioration | 1 |
| human_unified | Q1_explicit | inconclusive_precision | 9 |
| human_unified | Q1_explicit | noninferior | 26 |
| human_unified | Q1_explicit | reliable_deterioration | 1 |
| v6 | I_adaptive | inconclusive_precision | 11 |
| v6 | I_adaptive | noninferior | 25 |
| v6 | P_cardinality | inconclusive_precision | 17 |
| v6 | P_cardinality | noninferior | 18 |
| v6 | P_cardinality | reliable_deterioration | 1 |
| v6 | P_product | inconclusive_precision | 14 |
| v6 | P_product | noninferior | 21 |
| v6 | P_product | reliable_deterioration | 1 |
| v6 | Q1_explicit | inconclusive_precision | 13 |
| v6 | Q1_explicit | noninferior | 23 |

## Validated Workstream Findings

# Adoption Gate Audit

2924 original common228 items; 18 task/dataset outcomes; 432 prespecified component/outcome/metric checks; 0 eligible components.

Expected outcomes are regenerated from original task definitions with the original item_table scorer, not inferred from Q1 or another available contrast table. Qualitative phenomena without human outcomes remain descriptive, not numerical noninferiority tests. Pearson and original paper statistics are checked for every original dataset. Primary directional paper statistics are retained, never replaced by correlations.

The frozen gates remain: Brier difference <=-.001 and upper95<0; every behavioral lower95>-.05; >=90% shared-defined original items across BOTH mechanisms and ALL four paired seeds. Missing datasets or seeds fail coverage. Maximum available per-model coverage is not substituted for paired coverage. No new matrix draws are invented from network seeds. Paired cluster/seed resampling reuses original statistics and stable correlation moments.

adoption_outcomes.csv lists each dataset, shared denominator, undefined comparison, reliable deterioration (upper95<-.05), noninferiority (lower95>-.05), or insufficient precision. adoption_gates.csv separates computational, behavioral, and coverage failures and lists responsible datasets. adoption_old_vs_new.csv preserves frozen decisions alongside reaudited decisions. Nonsignificance never counts as noninferiority; no criteria were relaxed.


Shared-defined items are primary. Maximum coverage, item identities, original decision/LCA parameters, paired network seeds and independent environmental draws remain distinct. No thresholds were selected on human outcomes. Undefined quantities are not zero effects; nonsignificance is not equivalence.
