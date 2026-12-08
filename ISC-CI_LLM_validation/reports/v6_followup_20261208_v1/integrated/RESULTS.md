# V6 Follow-up: Semantic Structure and Cognitive Recovery



Exploratory, original architectures/objectives and human scoring; no paid API calls. All historical results preserved.



## Experiment1: Thematic Diagnostics

| condition              |   agreement |   argument2_rate |   mean_margin |   human_argument2_rate |
|:-----------------------|------------:|-----------------:|--------------:|-----------------------:|
| historical_human_min4  |    0.655172 |         0.646552 |      0.719847 |               0.982759 |
| original_reconstructed |    0.862069 |         0.853448 |      1.70545  |               0.982759 |
| released               |    0.913793 |         0.913793 |      1.76743  |               0.982759 |
| v5_nli_min4            |    0.633621 |         0.642241 |      1.04559  |               0.982759 |
| v6_k10_min4            |    0.193966 |         0.202586 |     -2.56333  |               0.982759 |
| v6_k10_random_min4     |    0.262931 |         0.25431  |     -2.09474  |               0.982759 |

Humans favor argument2 on57/58 items. A general preference shift and reduced thematic sensitivity are therefore hard to distinguish. Both argument contexts have the original premise structure; full item logits/geometry and new connecting features are saved. No causal stage attribution from raw overlap alone.



## Experiment2: NOVA

{
  "alias_policy": "Only Unicode NFC, case and whitespace normalization; no plural stemming, near-synonyms, manual disambiguation or 293-row inferred alias substitution.",
  "commit": "f79c0936fbdff695bf7d33d018b050603466b324",
  "coverage_status": {
    "exact": 297,
    "missing": 53
  },
  "duplicate_rows": 0,
  "features": 8202,
  "interpretation": "Raw cosine/mean-premise thematic diagnostics are not ISC-CI behavior. No NOVA models trained.",
  "matched_isc350": 297,
  "matched_iscci293": 258,
  "missing_cells": 0,
  "paper_title_concepts": 786,
  "reconciliation": "Actual release has 787 distinct nonmissing concepts. No justified extra row is identified; retain all release rows and explicitly report title mismatch.",
  "repository": "https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025",
  "rows": 787,
  "taxonomy": "No NOVA-to-ISC33 task assignments provided. Existing auxiliary targets apply only to exactly mapped original objects.",
  "training_recommendation": "Not ready for full original-domain training: obtain coverage for missing original objects and automate explicit task labels first. Do not fill absent objects with zero or synonyms."
}

NOVA raw geometry and mean-premise thematic overlap do not establish ISC-CI behavior. Match only explicit original names; no near-synonym substitution. The787/786 title discrepancy remains unresolved, not silently corrected.



## Experiment3: Encoder x Context

Twenty-four new fits, four paired seeds:V5/V6 crosses at both cutoffs and human/V6 crosses at the primary cutoff. Effects and interactions use original paper statistics with shared paired item/seed bootstrap draws. Context inventories/exposure differ and are reported, not controlled away.

| task     | dataset   | effect      | metric                |       mean |    ci_low |     ci_high |   seeds |   items | cells                                                                                | ci_method                                  | design        |
|:---------|:----------|:------------|:----------------------|-----------:|----------:|------------:|--------:|--------:|:-------------------------------------------------------------------------------------|:-------------------------------------------|:--------------|
| thematic | thematic  | encoder     | paper_statistic       | -0.206897  | -0.351347 | -0.0603448  |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | context     | paper_statistic       | -0.237069  | -0.318966 | -0.159483   |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | interaction | paper_statistic       |  0.0862069 | -0.112069 |  0.314655   |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | encoder     | directional_agreement | -0.224138  | -0.366379 | -0.0818966  |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | context     | directional_agreement | -0.237069  | -0.3125   | -0.163793   |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | interaction | directional_agreement |  0.0689655 | -0.133621 |  0.293103   |       4 |      58 | ["historical_human_min4", "human__v6_k10_min4", "v6_k10__human_min4", "v6_k10_min4"] | shared_crossed_cluster_item_seed_bootstrap | human_v6_min4 |
| thematic | thematic  | encoder     | paper_statistic       | -0.331897  | -0.489278 | -0.196121   |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | context     | paper_statistic       | -0.0689655 | -0.140086 |  0.00215517 |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | interaction | paper_statistic       |  0.0258621 | -0.12931  |  0.172414   |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | encoder     | directional_agreement | -0.344828  | -0.487069 | -0.217672   |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | context     | directional_agreement | -0.0560345 | -0.127155 |  0.0172414  |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | interaction | directional_agreement |  0.0344828 | -0.112069 |  0.172414   |       4 |      58 | ["v5_nli_min1", "v5_nli__v6_k10_min1", "v6_k10__v5_nli_min1", "v6_k10_min1"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min1    |
| thematic | thematic  | encoder     | paper_statistic       | -0.284483  | -0.456897 | -0.125      |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |
| thematic | thematic  | context     | paper_statistic       | -0.155172  | -0.228448 | -0.0839978  |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |
| thematic | thematic  | interaction | paper_statistic       | -0.0258621 | -0.198276 |  0.146552   |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |
| thematic | thematic  | encoder     | directional_agreement | -0.297414  | -0.461207 | -0.146498   |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |
| thematic | thematic  | context     | directional_agreement | -0.142241  | -0.217726 | -0.0646552  |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |
| thematic | thematic  | interaction | directional_agreement | -0.0344828 | -0.185345 |  0.12931    |       4 |      58 | ["v5_nli_min4", "v5_nli__v6_k10_min4", "v6_k10__v5_nli_min4", "v6_k10_min4"]         | shared_crossed_cluster_item_seed_bootstrap | v5_v6_min4    |

human_v6_min4: effects with paired intervals excluding zero: encoder -0.224 [-0.366,-0.082], context -0.237 [-0.312,-0.164]. Exploratory, unadjusted across datasets; this does not identify a unique causal percentage.
v5_v6_min1: effects with paired intervals excluding zero: encoder -0.345 [-0.487,-0.218]. Exploratory, unadjusted across datasets; this does not identify a unique causal percentage.
v5_v6_min4: effects with paired intervals excluding zero: encoder -0.297 [-0.461,-0.146], context -0.142 [-0.218,-0.065]. Exploratory, unadjusted across datasets; this does not identify a unique causal percentage.



## Experiments4/5: Completion and Nulls

Two frozen nested sequences at25/50/75% plus exact existing endpoints. Sequence0/seed0 intermediate pilot only; no automatic multi-seed extension. Fifteen independently seeded null constructions (five per type); draw0/seed0 per type fixed before geometry for cognitive screening. Finite constrained chains are not proven independent stationary draws. One training seed per pilot does not estimate seed uncertainty.



| condition                  | condition_label            |   induction_macro_r |   induction_datasets |   similarity_macro_r |   similarity_datasets |   asymmetry_agreement |   context_agreement |   thematic_agreement |   nonmonotonicity_agreement |
|:---------------------------|:---------------------------|--------------------:|---------------------:|---------------------:|----------------------:|----------------------:|--------------------:|---------------------:|----------------------------:|
| historical_human_min4      | historical_human_min4      |            0.473623 |                    5 |             0.561429 |                     9 |                 0.67  |            0.884146 |             0.655172 |                    0.5      |
| released                   | Released ISC-CI            |            0.521613 |                    5 |             0.557308 |                     9 |                 0.685 |            0.841463 |             0.913793 |                    0.746875 |
| v5_nli_min4                | v5_nli_min4                |            0.410957 |                    5 |             0.444036 |                     9 |                 0.52  |            0.835366 |             0.633621 |                    0.53125  |
| v6_k10_min4                | v6_k10_min4                |            0.516777 |                    5 |             0.509834 |                     9 |                 0.54  |            0.920732 |             0.193966 |                    0.49375  |
| v6_k10_random_min4         | v6_k10_random_min4         |            0.368126 |                    5 |             0.33737  |                     9 |                 0.475 |            0.908537 |             0.262931 |                    0.54375  |
| completion_025_min4        | completion_025_min4        |            0.487306 |                    5 |             0.444    |                     9 |                 0.62  |            0.829268 |             0.465517 |                    0.5375   |
| completion_050_min4        | completion_050_min4        |            0.466032 |                    5 |             0.468661 |                     9 |                 0.56  |            0.878049 |             0.241379 |                    0.5375   |
| completion_075_min4        | completion_075_min4        |            0.423295 |                    5 |             0.514337 |                     9 |                 0.62  |            0.878049 |             0.241379 |                    0.5875   |
| null_global_draw0_min4     | null_global_draw0_min4     |            0.149093 |                    5 |             0.210946 |                     9 |                 0.5   |            0.853659 |             0.448276 |                    0.55     |
| human__v6_k10_min4         | human__v6_k10_min4         |            0.491091 |                    5 |             0.572136 |                     9 |                 0.435 |            0.871951 |             0.383621 |                    0.45625  |
| null_k10_draw0_min4        | null_k10_draw0_min4        |            0.237255 |                    5 |             0.201827 |                     9 |                 0.54  |            0.902439 |             0.241379 |                    0.5125   |
| null_margin_k10_draw0_min4 | null_margin_k10_draw0_min4 |            0.406324 |                    5 |             0.324655 |                     9 |                 0.58  |            0.804878 |             0.103448 |                    0.5      |
| v5_nli__v6_k10_min1        | v5_nli__v6_k10_min1        |            0.389533 |                    5 |             0.438073 |                     9 |                 0.415 |            0.823171 |             0.517241 |                    0.4125   |
| v5_nli__v6_k10_min4        | v5_nli__v6_k10_min4        |            0.416718 |                    5 |             0.457747 |                     9 |                 0.525 |            0.865854 |             0.508621 |                    0.521875 |
| v6_k10__human_min4         | v6_k10__human_min4         |            0.526849 |                    5 |             0.526395 |                     9 |                 0.655 |            0.896341 |             0.396552 |                    0.53125  |
| v6_k10__v5_nli_min1        | v6_k10__v5_nli_min1        |            0.46638  |                    5 |             0.321424 |                     9 |                 0.405 |            0.835366 |             0.228448 |                    0.25     |
| v6_k10__v5_nli_min4        | v6_k10__v5_nli_min4        |            0.531503 |                    5 |             0.525944 |                     9 |                 0.53  |            0.896341 |             0.353448 |                    0.578125 |



## Experiment6: Local Screening

# Three local model families

| model                    | split       |   items |   positives |   threshold |   sensitivity |   specificity |   precision |   recall |    d_prime |    auroc |   average_precision |   forward_fraction |   tp |   fp |   tn |   fn |
|:-------------------------|:------------|--------:|------------:|------------:|--------------:|--------------:|------------:|---------:|-----------:|---------:|--------------------:|-------------------:|-----:|-----:|-----:|-----:|
| deberta_nli              | development |    1070 |         538 | 0.000456922 |      0.951673 |     0.0958647 |    0.515609 | 0.951673 |  0.351966  | 0.610497 |            0.639942 |           0.928037 |  512 |  481 |   51 |   26 |
| deberta_nli              | test        |    1100 |         536 | 0.000456922 |      0.945896 |     0.113475  |    0.503476 | 0.945896 |  0.394078  | 0.63331  |            0.628665 |           0.915455 |  507 |  500 |   64 |   29 |
| flan_t5_small            | development |    1070 |         538 | 0.399242    |      0.951673 |     0.056391  |    0.504931 | 0.951673 |  0.0744845 | 0.566883 |            0.568869 |           0.947664 |  512 |  502 |   30 |   26 |
| flan_t5_small            | test        |    1100 |         536 | 0.399242    |      0.921642 |     0.0638298 |    0.483366 | 0.921642 | -0.106393  | 0.58467  |            0.585514 |           0.929091 |  494 |  528 |   36 |   42 |
| qwen2_5_0_5b_instruction | development |    1070 |         538 | 0.157338    |      0.951673 |     0.180451  |    0.540084 | 0.951673 |  0.741635  | 0.660648 |            0.652826 |           0.885981 |  512 |  436 |   96 |   26 |
| qwen2_5_0_5b_instruction | test        |    1100 |         536 | 0.157338    |      0.942164 |     0.150709  |    0.513211 | 0.942164 |  0.535372  | 0.704107 |            0.715183 |           0.894545 |  505 |  479 |   85 |   31 |

Same frozen4000 cells, object-and-feature-disjoint partitions, thresholds selected on development only. Instruction model uses chat-formatted atomic applicability and normalized True/False next-token logits, not calibrated probability of ground truth. Uncertain Luna cells are preserved separately and never used to tune binary thresholds. No paid inference, feature-matrix edits, or cognitive training.




## Experiment7: Uncollected Plan

# Feature-first plan: NOT collected

{
  "unique_associations": 35000,
  "base_requests": 748,
  "base_input_tokens": 2677266.0,
  "base_output_tokens": 597164.0,
  "expected_adjudication_requests": 747.8688883245588,
  "expected_adjudication_input_tokens": 3371735.3444546093,
  "expected_adjudication_output_tokens": 597091.043804044,
  "expected_retry_requests": 29.917377766491178,
  "expected_total_requests": 1525.78626609105,
  "upper_total_requests": 2992,
  "input_token_bound": 8258842,
  "output_token_cap_total": 2167972,
  "expected_base_usd": 0.6332402500000001,
  "expected_adjudication_usd": 0.7200124399588481,
  "expected_retry_usd": 0.027065053799176963,
  "expected_usd": 1.3803177437580252,
  "upper_base_usd": 2.1163412499999996,
  "expected_usd_correlated_cell_lower": 0.7928044860000001,
  "expected_usd_correlated_cell_upper": 1.38040221,
  "upper_adjudication_usd": 2.37148425,
  "upper_retry_usd": 4.4878255,
  "upper_usd": 8.975651,
  "max_input_token_surrogate": 3703.0,
  "max_input_token_bound": 11615,
  "max_output_token_cap": 2939,
  "repeated_sensitivity_associations": 1600,
  "production_authorized": false,
  "initial_judges": 1,
  "upper_policy": "All requests adjudicated and every primary/adjudication retried once; byte-based input and output-cap reservations.",
  "pricing": "Reused prior frozen ledger pricing, not newly provider-verified. Surrogate token expectation; provider billed tokens unknown.",
  "budget_policy": "No new run ID or spending authorization established. Existing transactional ledger unchanged. Revised authorization required before any dispatch."
}

The100-feature inclusion probabilities and all35000 association regions are frozen. Prompt/schema, neighbor masks, order/batch checks and per-request costs are saved. No production calls or new ledger entries were made; separate budget authorization is required.




## Boundaries and Next Decision

Do not choose an optimal completion level on these external human benchmarks or launch architecture/production sweeps. Use factorial intervals to decide whether a held-constant-stage ablation is warranted; prespecify that follow-up separately. No new feature-first authorization exists.

NOVA cannot become a faithful350-object condition until53 unmatched original objects and automated semantic-task assignments are addressed. Screening performance against Luna insideK10 is proxy validation, not evidence of exhaustive-domain recall.

Provisional next-generation procedure: preserve original identities and feature provenance, generate liberally, consolidate only verified equivalents, then complete associations with explicit uncertain states. Use crossed-stage results to prioritize encoder/task structure versus context-feature distribution. Do not adopt a local screen unless held-out recall and a useful reduction in forwarded cells both hold; confirm performance outsideK10 using the separately authorized feature-first pilot before scaling.

Scaling to novel concepts/DRM requires an explicit concept count and feature vocabulary. Evaluate cost as N_objects x N_features x measured forward fraction x verification unit cost; forwarding outsideK10 is unknown. Budget scenarios are not guarantees. Released293 projection has280 unique source objects,13 repeated rows and27 unverified aliases; verified266 sensitivity is separate.



## Reproduction

`PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_v6_followup.py --background`

All configuration, target/source hashes, exact seeds, model manifests, scorer checks, trials, datasets, confidence intervals and figures are stored under the versioned artifact/report directories.



## Separately Authorized Feature-First Pilot

# Feature-first100 pilot

{
  "budget": {
    "accounted_usd": 0.764302,
    "remaining_usd": 9.235698,
    "requests": 1175,
    "reserved_usd": 0.028932,
    "run_cap_usd": 10.0,
    "settled_usd": 0.73537,
    "states": {
      "abandoned_reserved": 16,
      "complete": 1159
    }
  },
  "complete": false,
  "completed_batches": 742,
  "expected_batches": 748,
  "known_associations": 34700,
  "main_associations": 35000,
  "matrices_unchanged": true,
  "no_training": true,
  "status_counts": {
    "missing": 300,
    "negative": 28380,
    "positive": 4630,
    "uncertain": 1690
  }
}

| region        | same_source_category   |   cells |   explicit_binary |   positives |   uncertain |   missing |   weighted_positive_total |   weighted_binary_yield |
|:--------------|:-----------------------|--------:|------------------:|------------:|------------:|----------:|--------------------------:|------------------------:|
| k10           | False                  |      10 |                 9 |           2 |           0 |         1 |                    19.2   |               0.024607  |
| k10           | True                   |    2419 |              2198 |        1224 |         169 |        52 |                 44080.9   |               0.353782  |
| k20_minus_k10 | False                  |     157 |               131 |          36 |          26 |         0 |                   957.033 |               0.216556  |
| k20_minus_k10 | True                   |    1053 |               911 |         373 |         114 |        28 |                 35626.7   |               0.277778  |
| outside_k20   | False                  |   30356 |             28838 |        2324 |        1325 |       193 |                318592     |               0.0813167 |
| outside_k20   | True                   |     444 |               395 |         154 |          33 |        16 |                 26597.2   |               0.411883  |
| source        | True                   |     561 |               528 |         517 |          23 |        10 |                 15751.5   |               0.913602  |

| neighborhood   |   weighted_feature_first_positive_recall | denominator_excludes_uncertain_and_missing   | source_assignments_included   |
|:---------------|-----------------------------------------:|:---------------------------------------------|:------------------------------|
| k10            |                                 0.135526 | True                                         | True                          |
| k20            |                                 0.218365 | True                                         | True                          |

These are feature-first proxy judgments, not independent human ground truth. Uncertain/missing cells are explicit, not negatives. K10/K20 recall is relative to this frozen stratified feature sample and prompting protocol. No original semantic matrix changed or cognitive models retrained from these labels. Batch/order agreement, prompt-direction overlap, weighted region yields and feature-cluster intervals are separate outputs. No further collection authorized by unused balance.

