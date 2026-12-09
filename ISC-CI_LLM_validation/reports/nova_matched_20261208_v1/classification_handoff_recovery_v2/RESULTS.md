# NOVA Classification Handoff Recovery

All844 batches completed and6993 final NOVA labels were already saved. The collector stopped during its downstream readiness check because historical V5/V6 label files used the CSV header `index` instead of `feature_id`. The loader now accepts that known header only for those sources, and still requires unique feature IDs exactly matching the associated matrix and integer task IDs0..32. The original label CSVs, feature matrices, classifications and uncertainty flags remain unchanged. No paid calls were retried and no models were trained.

{
  "complete": true,
  "label_handoff_ready": true,
  "batches_completed": 844,
  "batches_expected": 844,
  "failed_batches": 0,
  "features_labeled": 6993,
  "expected_features": 6993,
  "labels_pending": 0,
  "uncertain_features": 3466,
  "out_of_inventory_features": 226,
  "per_condition_labels": {
    "nova": 6993,
    "human": 2460,
    "v5": 10239,
    "v6": 11252,
    "v6_random": 11252
  },
  "budget": {
    "run_cap_usd": 10,
    "accounted_usd": 1.339062,
    "settled_usd": 1.339062,
    "reserved_usd": 0,
    "states": {
      "complete": 1694
    }
  },
  "recovery": "Read historical index header as feature_id in memory only; strict matrix-ID coverage checks preserved",
  "all_label_files_and_matrices_unchanged": true,
  "no_new_api_calls": true,
  "no_training": true,
  "supersedes_stale_status": "/Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/artifacts/nova_matched_20261208_v1/classification/status.json"
}

This new recovery status supersedes the stale840/844 collection-status snapshot; that original snapshot and failure log remain preserved. Uncertain assignments are not human-verified ground truth.
