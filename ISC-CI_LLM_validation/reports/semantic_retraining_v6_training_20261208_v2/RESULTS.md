# V6 Full ISC40 -> ISC-CI400 Results

Twelve new ISC models and24 matched ISC-CI models;four paired seeds. Original350-object semantic training,33 semantic+3 auxiliary tasks,355 original auxiliary outputs. Stage2 uses frozen64D sigmoid hubs,original293-row projection,128D hidden layers,400 epochs,original zero padding and scoring. No paid calls.
Two context variants:at least4 positive object rows,or all nonempty features with the existing capped-support sampler. Native-loop exact prefix tests and original scorer parity are required. No architecture,threshold,duration or prompt selection against human behavior.
All canonical tasks reuse prior exact-description automated labels. Alias conflicts,uncertain and out-of-taxonomy flags are preserved. These are not human-verified classifications.

{
  "all_automated_not_human_validated": true,
  "features": 12715,
  "member_conflicts": 544,
  "missing_labels": 0,
  "new_paid_calls_required": 0,
  "out_of_inventory": 180,
  "policy": "Reuse each exact canonical description's existing final numeric task label. Preserve all uncertainty/out-of-inventory flags and alias conflicts; no majority override, new calls, or dropping nonempty features.",
  "uncertain": 5075
}

## Feature Targets and Random Control

Original assigned V5 positives plus explicit V6 positive judgments define binary presence. Verified negative,uncertain,missing and unjudged states remain distinct in provenance but all contribute zero to the unchanged full-vector BCE target. Zero does not mean verified negative ground truth. Random additions are synthetic null targets,not new applicability judgments.
The random control preserves350-domain row/column margins exactly and293-projected margins by restricting swaps to equal-projection-multiplicity rows. The K10 structural zeros,finite mixing trace and original-edge overlap are reported. One frozen random matrix is trained with four seeds;between-random-matrix uncertainty is not estimated.

## Raw Feature Geometry

condition,participant_cutoff_strictly_greater_than,feature_count,singleton_features,singleton_fraction,features_ge2,features_ge3,features_ge4,positive_object_feature_cells,density,mean_objects_per_feature,mean_shared_features_per_object_pair,fraction_object_pairs_sharing_a_feature,mean_object_jaccard,empty_objects,human_rdm_spearman,human_rdm_pearson,human_rdm_valid_pairs
v5_nli,0,12715,10307,0.8106173810460087,2408,1085,620,18790,0.0042222347059153,1.4777821470703894,0.4224314367580843,0.2032910356119525,0.0042970281811889,0,0.3715229376062843,0.5893320628435665,61075
v6_k10,0,12715,4495,0.3535194651985843,8220,6336,5109,69285,0.0155687882703218,5.449075894612662,8.971756037658617,0.7912075317232911,0.0269143097525093,0,0.6060676446546018,0.9191803329609431,61075
v6_k10_random,0,12715,4495,0.3535194651985843,8220,6336,5109,69285,0.0155687882703218,5.449075894612662,8.971756037658617,0.8209578387228817,0.0265073666323505,0,0.6168616012557608,0.922165540675463,61075


## All Human Tasks

stage2/statistics/summary.csv contains aggregate and individual original human dataset statistics and paired item/seed95% intervals;paired_contrasts.csv contains completion-vs-V5,completion-vs-random,cutoff and historical reference comparisons. Original scorer measures and auxiliary correlations/CV errors remain separate. Verified266-object sensitivity is exported independently. Six human task families/18 dataset combinations are separate from qualitative simulation phenomena.
stage1/ contains original234 similarity triplets under all frozen stimulus mappings,learning curves and seed-level semantic geometry. controls/ reproduces original ISC control adaptation and human comparisons,including literal all-network updates and partial bias transfer;the original200-epoch safety cap is retained and nonconverged fits are flagged. RoundThings uses a different human object inventory;no invented cross-inventory matches. Historical30/70 control results are labeled rather than misrepresented as epoch40.

## Interpretation Policy

Answer the primary questions using paired learned representations and external human behavior,not the rawRDM improvement alone. Random controls retain neighbor-retrieval structure and matched degrees;their geometry may remain high. Fixed episode budgets dilute per-feature exposure and change effective one/two-shot mix when prevalence changes. These are reported design effects,not grounds to change settings after seeing outcomes.
No hidden-unit coordinates are aligned or averaged across independently initialized networks. Comparisons use object/context RDMs and item-level predictions. The inherited40-epoch choice was investigator-selected after earlier curves and remains exploratory,not preregistered confirmation.

## Reproduction

Run python ISC-CI_LLM_validation/run_v6_training.py --stage preflight,then --stage prepare,then --stage all --workers2 (use --workers 2 as separate arguments). Long jobs may use --stage background. Outputs,checkpoints,optimizer/RNG resumes,matrices,labels,randomization and raw predictions are preserved under the versioned run. No original experiment is overwritten.
