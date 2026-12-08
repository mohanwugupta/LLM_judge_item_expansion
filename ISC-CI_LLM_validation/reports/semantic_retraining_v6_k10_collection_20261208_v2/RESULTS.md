# V6 K10 Applicability Completion

Exploratory one-initial-judge Luna completion on NLI-consolidated V5,all350 objects,all frozen K10 candidates,no feature subsampling. No source matrix edits or ISC/ISC-CI retraining.

## Collection

{
  "adjudicated_cells": 110856,
  "association_status_counts": {
    "negative": 85272,
    "positive": 50495,
    "uncertain": 11617
  },
  "associations_evaluated": 147384,
  "batches_completed": 6063,
  "batches_expected": 6063,
  "budget": {
    "accounted_usd": 4.009209375,
    "remaining_usd": 10.990790625,
    "requests": 10570,
    "reserved_usd": 0.0,
    "run_cap_usd": 15.0,
    "settled_usd": 4.009209375,
    "states": {
      "complete": 10570
    }
  },
  "complete": true,
  "failed_batches": 0,
  "source_matrix_unchanged": true,
  "stage": "finished",
  "total_candidates": 147384,
  "training_launched": false,
  "uncertain_not_negative": true
}

## Coverage

{
  "original_singletons": 10307,
  "after_singletons": 4495,
  "singleton_features_gaining_objects": 5812,
  "originally_ge4_features": 620,
  "after_ge4_features": 5109,
  "positive_associations_added": 50495,
  "features_gaining_objects": 7988,
  "original_total_positive_cells": 18790,
  "after_total_positive_cells": 69285,
  "source_matrix_sha256": "96ae3ceeca9d2cc3614c62dd7a23ba4fbed2d1a5ca116b94ac1e905585b24420"
}

## Raw Human Feature-RDM Agreement

| Condition | Features | Singleton fraction | Density | Human RDM Spearman | Human RDM Pearson |
|---|---:|---:|---:|---:|---:|
| V5_before | 12715 | 0.8106 | 0.004222 | 0.3715 | 0.5893 |
| V6_K10_presence_only | 12715 | 0.3535 | 0.015569 | 0.6061 | 0.9192 |

## Interpretation

Positive yield is measured only within a semantic-neighbor shortlist. Without independently judged excluded cells,we cannot estimate missed-positive recall or claim K10 recovers the whole missing matrix. Same-model adjudication is not independent human validation.
The presence-only union and separate state-code matrix preserve negative,uncertain,missing and unjudged cells distinctly. Existing V5 assignments remain untouched,including prior source conflicts. Zeros in the presence-only export are not all verified negatives; no complete ground-truth applicability matrix or automatic training handoff is claimed.
Human reference is the original350x2541 semantic feature matrix,not behavioral ratings or learned ISC representations. Geometry changes may reflect increased density/sharing mechanically. No judgment thresholds,prompts or training settings were selected using this result.

Reproduce: .venv/bin/python ISC-CI_LLM_validation/v6_completion_results.py
