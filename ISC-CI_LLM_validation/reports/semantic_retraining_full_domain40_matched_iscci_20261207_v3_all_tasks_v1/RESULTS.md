# All Human-Task Results: Matched ISC40 to ISC-CI

52 new matched models plus eight reference models:15 conditions, four seeds each. All six observed-human task families were evaluated, comprising18 task/dataset combinations.
The models were trained on their own semantic feature environments, NOT on these behavioral judgments. Supplemental measurement mappings use cross-validation; the original paper statistics retain their original scoring.

## Overview

| Condition | Induction r* | Similarity r* | Asymmetry agreement | Context agreement | Thematic agreement | Nonmonotonicity agreement |
|---|---:|---:|---:|---:|---:|---:|
| Released ISC-CI | 0.522 | 0.557 | 68.5% | 84.1% | 91.4% | 74.7% |
| Original reconstruction | 0.498 | 0.559 | 67.0% | 87.8% | 86.2% | 75.6% |
| Human ISC40 | 0.474 | 0.561 | 67.0% | 88.4% | 65.5% | 50.0% |
| Luna V3 A | 0.367 | 0.313 | 54.0% | 78.0% | 57.8% | 64.7% |
| Luna V3 B | 0.319 | 0.316 | 49.5% | 79.9% | 66.8% | 60.0% |
| Luna V3 C | 0.344 | 0.288 | 55.5% | 76.2% | 71.6% | 63.4% |
| Luna V3.1 A | 0.320 | 0.312 | 45.0% | 76.8% | 47.4% | 59.7% |
| Luna V3.1 B | 0.478 | 0.442 | 55.5% | 81.1% | 50.9% | 58.4% |
| Luna V3.1 C | 0.394 | 0.371 | 66.0% | 83.5% | 55.2% | 64.7% |
| V4 A - Original threshold (>0) | 0.352 | 0.308 | 46.5% | 78.7% | 38.8% | 67.5% |
| V4 A - Stricter threshold (>=1) | 0.360 | 0.322 | 50.5% | 82.3% | 36.6% | 68.4% |
| V4 B - Original threshold (>0) | 0.447 | 0.447 | 51.5% | 82.9% | 51.7% | 59.4% |
| V4 B - Stricter threshold (>=1) | 0.451 | 0.450 | 55.0% | 83.5% | 52.6% | 58.7% |
| V4 C - Original threshold (>0) | 0.398 | 0.377 | 63.0% | 75.6% | 48.7% | 61.6% |
| V4 C - Stricter threshold (>=1) | 0.406 | 0.384 | 64.5% | 82.9% | 55.6% | 65.0% |

*The correlation columns are descriptive equal-weight means of the five induction datasets and nine similarity domains, not pooled correlations or new paper dependent measures. Directional agreement uses all original items:50 asymmetry,41 context,58 thematic and80 nonmonotonicity. It is NOT argument-2 preference. Original selected-item statistics remain separately exported.
Uncertainty and paired comparisons remain in the frozen source statistics directory; individual dataset/metric intervals are copied without numerical changes. This overview does not define a fitted overall performance score or establish equivalence.

## Complete Dataset Coverage

- Induction: Bhatia Experiments1/3, Han Experiment2, Osherson Experiment4, and Rips.
- Similarity: birds, clothing, fish, insects, mammals, reptiles, tools, vehicles and weapons.
- Asymmetry, context effects, thematic inference and context-dependent nonmonotonicity.

## Qualitative Simulation Reporting Correction

The seventh family contains7000 qualitative simulation arguments per model, without observed item-level human judgments. It is not an additional human-rating benchmark.
The original export phenomena_statistics.csv accidentally pooled all conditions and seeds. Its pooled t-tests must NOT be interpreted as condition-specific results. Raw model/item predictions and the six human-task statistics were unaffected.
This supplement reruns the unchanged original phenomenon-statistics helper separately for each condition and seed. The descriptive across-seed effect table is separate. Per-seed t-tests concern simulated arguments, not independent human subjects; no cross-model pooling or model retraining is performed.

## Interpretation

Recovery is mixed across tasks. Luna V3.1B and V4B retain relatively strong induction performance but lower overall similarity prediction than the human-trained models. Some induction datasets are well recovered while others are substantially weaker. V4 pruning does not uniformly improve the parent feature spaces.
The original reference remains stronger on thematic/nonmonotonicity directions. The new human pipeline also fails to fully reproduce those original effects, so differences are not exclusively an LLM-feature failure.
This is a post-hoc40-epoch comparison. Original projection aliases, source-only unjudged zeros, context-prevalence filtering and empty-object caveats remain unchanged. No behavioral data tuned features or thresholds.

## Frozen Source

Original predictions, CV errors, uncertainty, reliability and representation comparisons: [semantic_retraining_full_domain40_matched_iscci_20261207_v3](/Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/reports/semantic_retraining_full_domain40_matched_iscci_20261207_v3).
