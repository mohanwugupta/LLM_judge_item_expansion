# V6: Does Completion Survive Cognitive Model Training?

Four paired seeds in each ofthree new feature environments. Twelve ISC40 encoders and24 matched ISC-CI400 models. Historical models and human observations reused,not refit or selected. No new API calls.

## Methods and Provenance

Stage1 uses all350 original objects,all12715 nonempty semantic features,existing33 semantic task IDs and355 original size/category/name outputs. Literal original architecture/Adam.05/batch64/full-vector BCE and the approved full-target parser are unchanged. Semantic and auxiliary learning curves and exposure/update counts are saved.
Every exact canonical description reuses its final automated Luna task assignment;544 alias conflicts,5075 uncertain canonical labels and180 out-of-inventory flags remain explicit. No majority relabeling,feature dropping,or unapproved classification calls.
Stage2 uses the frozen64D hubs and original293-row projection (280 unique rows,13 reuses,27 unverified aliases). Both>=4 and all-nonempty contexts retain128D layers,400epochs,1024episodes/epoch,batch128,Adam.001,task-loss weight.5,original zero padding and averaging. The established capped-support sampler is exact-native on eligible features and never duplicates singleton support.
Zero targets retain the original objective:only existing positives and explicit new positive judgments are1. Negative,uncertain,missing and unjudged states stay distinct in a separate provenance matrix,but all are0 for the binary training objective. Thus0 does not mean verified negative. Synthetic randomized positives are explicitly a null condition,not scientific judgments.
The null randomizes only added edges inside K10,preserving full350 row/column degrees and both projected retention variants exactly. Symmetric checkerboard swaps use equal-projection-multiplicity rows and fixed projected-prevalence strata. Finite mixing and structurally locked edges limit randomization;one frozen null matrix does not estimate between-matrix uncertainty.

##1. Learned Semantic Representations

- v5_nli: mean hub RDM agreement with human norms=0.1553;with independently retrained human hubs=0.2691;with released ISC=0.2673.
- v6_k10: mean hub RDM agreement with human norms=0.0428;with independently retrained human hubs=0.1072;with released ISC=0.1286.
- v6_k10_random: mean hub RDM agreement with human norms=0.0092;with independently retrained human hubs=0.1398;with released ISC=0.1878.

### Original ISC Human Tasks

Triplet majority-choice agreement across the four frozen stimulus mappings:
- v5_nli: mapping0=60.8% [55.7%,65.6%], mapping1=60.7% [55.3%,65.6%], mapping2=60.9% [55.7%,65.8%], mapping3=60.8% [55.3%,65.8%].
- v6_k10: mapping0=62.9% [57.1%,68.8%], mapping1=63.2% [57.5%,68.9%], mapping2=62.8% [56.8%,68.8%], mapping3=63.1% [57.4%,68.9%].
- v6_k10_random: mapping0=61.9% [56.9%,66.8%], mapping1=61.8% [56.8%,66.7%], mapping2=61.5% [56.5%,66.6%], mapping3=61.4% [56.4%,66.6%].
- human_stage1_350_original_tasks_fulltargets: mapping0=64.9% [59.3%,70.1%], mapping1=64.7% [59.2%,70.0%], mapping2=64.9% [59.3%,70.1%], mapping3=64.7% [59.2%,70.0%].
- released_original_isc: mapping0=65.2% [60.4%,69.8%], mapping1=65.2% [60.4%,69.9%], mapping2=65.3% [60.5%,69.8%], mapping3=65.3% [60.5%,69.8%].

Control-learning agreement with the original human RT/error condition profiles:
- v5_nli: rt Pearson=0.539 [0.416,0.642],converged=4/4, error Pearson=0.992 [0.896,0.993],converged=4/4.
- v6_k10: rt Pearson=0.577 [0.486,0.662],converged=4/4, error Pearson=0.987 [0.917,0.991],converged=4/4.
- v6_k10_random: rt Pearson=0.579 [0.481,0.672],converged=4/4, error Pearson=0.990 [0.925,0.993],converged=4/4.
- human40: rt Pearson=0.578 [0.474,0.670],converged=4/4, error Pearson=0.991 [0.927,0.993],converged=4/4.
- released: rt Pearson=0.595 [0.499,0.681],converged=4/4, error Pearson=0.989 [0.927,0.991],converged=4/4.

Input and learned geometry are separate:three_level_summary.csv contains both alongside seed-level uncertainty. No hidden-unit coordinate alignment or averaging.

##2. Human Prediction

| Condition | Induction macro r | Similarity macro r | Asymmetry | Context | Thematic | Nonmonotonicity |
|---|---:|---:|---:|---:|---:|---:|
| original_reconstructed | 0.498 | 0.559 | 67.0% | 87.8% | 86.2% | 75.6% |
| historical_human_min4 | 0.474 | 0.561 | 67.0% | 88.4% | 65.5% | 50.0% |
| released | 0.522 | 0.557 | 68.5% | 84.1% | 91.4% | 74.7% |
| historical_v3_1_A_min4 | 0.320 | 0.312 | 45.0% | 76.8% | 47.4% | 59.7% |
| historical_v3_1_B_min4 | 0.478 | 0.442 | 55.5% | 81.1% | 50.9% | 58.4% |
| historical_v3_1_C_min4 | 0.394 | 0.371 | 66.0% | 83.5% | 55.2% | 64.7% |
| historical_v3_A_min4 | 0.367 | 0.313 | 54.0% | 78.0% | 57.8% | 64.7% |
| historical_v3_B_min4 | 0.319 | 0.316 | 49.5% | 79.9% | 66.8% | 60.0% |
| historical_v3_C_min4 | 0.344 | 0.288 | 55.5% | 76.2% | 71.6% | 63.4% |
| historical_v4_source_v3_1_A_calibrated_min4 | 0.360 | 0.322 | 50.5% | 82.3% | 36.6% | 68.4% |
| historical_v4_source_v3_1_A_locked_min4 | 0.352 | 0.308 | 46.5% | 78.7% | 38.8% | 67.5% |
| historical_v4_source_v3_1_B_calibrated_min4 | 0.451 | 0.450 | 55.0% | 83.5% | 52.6% | 58.7% |
| historical_v4_source_v3_1_B_locked_min4 | 0.447 | 0.447 | 51.5% | 82.9% | 51.7% | 59.4% |
| historical_v4_source_v3_1_C_calibrated_min4 | 0.406 | 0.384 | 64.5% | 82.9% | 55.6% | 65.0% |
| historical_v4_source_v3_1_C_locked_min4 | 0.398 | 0.377 | 63.0% | 75.6% | 48.7% | 61.6% |
| historical_human_min1 | 0.513 | 0.543 | 60.0% | 87.2% | 57.3% | 21.6% |
| historical_v3_1_A_min1 | 0.241 | 0.157 | 52.5% | 69.5% | 52.2% | 20.3% |
| historical_v3_1_B_min1 | 0.433 | 0.223 | 50.0% | 79.9% | 50.0% | 24.1% |
| historical_v3_1_C_min1 | 0.311 | 0.152 | 51.0% | 71.3% | 59.5% | 25.6% |
| historical_v3_A_min1 | 0.317 | 0.162 | 49.0% | 74.4% | 56.0% | 23.8% |
| historical_v3_B_min1 | 0.175 | 0.149 | 54.5% | 75.6% | 50.0% | 27.2% |
| historical_v3_C_min1 | 0.282 | 0.135 | 43.0% | 73.8% | 69.8% | 22.2% |
| historical_v4_source_v3_1_A_calibrated_min1 | 0.322 | 0.145 | 51.5% | 75.0% | 46.6% | 18.4% |
| historical_v4_source_v3_1_A_locked_min1 | 0.260 | 0.149 | 49.0% | 73.2% | 46.1% | 21.9% |
| historical_v4_source_v3_1_B_calibrated_min1 | 0.370 | 0.224 | 39.5% | 81.1% | 45.3% | 27.5% |
| historical_v4_source_v3_1_B_locked_min1 | 0.373 | 0.230 | 40.5% | 78.0% | 45.7% | 27.2% |
| historical_v4_source_v3_1_C_calibrated_min1 | 0.279 | 0.168 | 54.0% | 70.7% | 54.7% | 22.2% |
| historical_v4_source_v3_1_C_locked_min1 | 0.275 | 0.156 | 49.5% | 71.3% | 57.8% | 26.2% |
| v5_nli_min4 | 0.411 | 0.444 | 52.0% | 83.5% | 63.4% | 53.1% |
| v5_nli_min1 | 0.307 | 0.231 | 52.0% | 81.7% | 59.1% | 25.6% |
| v6_k10_min1 | 0.516 | 0.520 | 45.5% | 90.2% | 19.0% | 41.2% |
| v6_k10_min4 | 0.517 | 0.510 | 54.0% | 92.1% | 19.4% | 49.4% |
| v6_k10_random_min1 | 0.359 | 0.339 | 44.0% | 89.0% | 27.2% | 46.2% |
| v6_k10_random_min4 | 0.368 | 0.337 | 47.5% | 90.9% | 26.3% | 54.4% |

Induction/similarity macros are descriptive equal-weight means of5/9 original dataset correlations,not pooled correlations or a fitted overall score. Other columns use agreement with observed human direction,NOT argument2 preference. All18 datasets,original dependent measures,CV-only measurement mappings,and crossed item/seed95% intervals remain individually available. Dataset-wise paired intervals are not multiplicity-adjusted confirmatory tests.

##3. Completion Versus Consolidation and Random Density

- completion_vs_consolidation, prevalence>=1: descriptive improvement in 4/6 overview measures; induction_macro_r +0.2089, similarity_macro_r +0.2887, asymmetry_agreement -0.0650, context_agreement +0.0854, thematic_agreement -0.4009, nonmonotonicity_agreement +0.1562.
- completion_vs_consolidation, prevalence>=4: descriptive improvement in 4/6 overview measures; induction_macro_r +0.1058, similarity_macro_r +0.0658, asymmetry_agreement +0.0200, context_agreement +0.0854, thematic_agreement -0.4397, nonmonotonicity_agreement -0.0375.
- completion_vs_random, prevalence>=1: descriptive improvement in 4/6 overview measures; induction_macro_r +0.1566, similarity_macro_r +0.1805, asymmetry_agreement +0.0150, context_agreement +0.0122, thematic_agreement -0.0819, nonmonotonicity_agreement -0.0500.
- completion_vs_random, prevalence>=4: descriptive improvement in 4/6 overview measures; induction_macro_r +0.1487, similarity_macro_r +0.1725, asymmetry_agreement +0.0650, context_agreement +0.0122, thematic_agreement -0.0690, nonmonotonicity_agreement -0.0500.

These are descriptive directions,not six independent tests. Formal paired item/seed differences for each original dataset are in stage2/statistics/paired_contrasts.csv. The random control conditions on semantic retrieval and degrees,so its geometry can remain high;inspect actual rewired-edge fractions rather than calling it unconstrained random noise.

##4. Does Completion Reduce the No-Cutoff Penalty?

- asymmetry_agreement: no-cutoff minus>=4 is +0.0000 forV5,-0.0850 forV6,-0.0350 forrandom;completion change in cutoff sensitivity=-0.0850.
- context_agreement: no-cutoff minus>=4 is -0.0183 forV5,-0.0183 forV6,-0.0183 forrandom;completion change in cutoff sensitivity=+0.0000.
- induction_macro_r: no-cutoff minus>=4 is -0.1039 forV5,-0.0008 forV6,-0.0088 forrandom;completion change in cutoff sensitivity=+0.1031.
- nonmonotonicity_agreement: no-cutoff minus>=4 is -0.2750 forV5,-0.0813 forV6,-0.0812 forrandom;completion change in cutoff sensitivity=+0.1937.
- similarity_macro_r: no-cutoff minus>=4 is -0.2127 forV5,+0.0102 forV6,+0.0021 forrandom;completion change in cutoff sensitivity=+0.2229.
- thematic_agreement: no-cutoff minus>=4 is -0.0431 forV5,-0.0043 forV6,+0.0086 forrandom;completion change in cutoff sensitivity=+0.0388.

A more positive difference is less harmful/more beneficial removal of the cutoff on that measure. Fixed episode budgets and effective one/two-shot mixes are design effects,not reasons to change the frozen training schedule.

##5. Remaining Human Gap and ISC Controls

remaining_human_baseline_gap.csv reports human-minus-model gaps for every overview measure and both cutoff variants. Original ISC234-triplet results with all four frozen stimulus mappings and paired intervals are in stage1/. The control-learning replication uses native stimuli,adaptation,noise,ANOVAs and the original8 factorial human condition cells. Human40 and released models are matched reference control fits;historical30/70 controls are labeled separately.
Controls that hit the inherited200-epoch safety limit are not described as converged. RoundThings contains a different object inventory;no item-level alignment was invented. Human reliability and verified266-object sensitivity accompany the full original293-row analysis.

## Uncertainty and Follow-Ups

Representational table intervals resample model seeds with fixed probes;behavioral intervals resample human item clusters and model seeds using existing utilities. CV mappings are fixed within the inherited bootstrap. Qualitative simulation phenomena are separate from observed human tests. No architecture,epochs,thresholds or labels were tuned using these results.
Any follow-up should be separately specified after inspecting the matched V6-minus-V5 and V6-minus-random contrasts,classification uncertainty and null mixing. No larger architecture,longer training,new labeling or feature judging is automatically launched.

## Files

Base frozen methods/checkpoints/item predictions:../semantic_retraining_v6_training_20261208_v2/ . Consolidated three-level table,descriptive primary comparisons,individual dataset statistics and learning curves are here. Full randomization and source/provenance manifests are in the corresponding artifacts directory.
