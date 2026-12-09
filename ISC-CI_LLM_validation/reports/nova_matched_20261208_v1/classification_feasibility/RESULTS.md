# NOVA Semantic-Task Classification Feasibility

{
  "total_nonempty_nova_features": 6993,
  "reusable_exact_descriptions": 246,
  "unresolved_features": 6747,
  "conflicting_cached_labels": 0,
  "initial_requests": 844,
  "expected_adjudication_feature_fraction": 0.3955857743527724,
  "expected_adjudication_requests": 333.87439355373994,
  "expected_usd": 1.2473323671840633,
  "expected_initial_usd": 0.8385595937499999,
  "expected_adjudication_usd": 0.3843152760382975,
  "expected_retry_usd": 0.02445749739576595,
  "conservative_upper_usd": 9.531591749999999,
  "maximum_requests": 3376,
  "classification_output_cap": 2048,
  "conservative_note": "All unresolved features adjudicated; two attempts per phase. Every adjudication input is budgeted at the full frozen16000-token live admission ceiling, not the512-character illustrative prior. Initial inputs use the smaller of byte bound and admission ceiling. Live admission reserves the actual payload before dispatch and stops at a separately authorized cap.",
  "pricing": {
    "accounted_input_upper_rate_per_million": 0.125,
    "accounting_policy": "Conservative upper cost: all input tokens at max standard input/cache-write rate; no cache discounts assumed; reasoning included in output, not double counted",
    "cache_write_per_million": 0.125,
    "cached_input_per_million": 0.01,
    "input_per_million": 0.1,
    "output_per_million": 0.5,
    "source_url": "https://developers.openai.com/api/docs/models/gpt-6-luna",
    "verified_at": "2026-11-23"
  },
  "pricing_verification_date": "2026-12-08",
  "pricing_source": "https://developers.openai.com/api/docs/models/gpt-6-luna",
  "token_assumptions": "Expected tokens use existing pinned surrogate tokenizer and real cached explanation lengths plus256reasoning tokens. Byte-based bounds are not provider token counts. No cache discounts assumed.",
  "paid_calls_authorized": false,
  "ledger_mutated": false,
  "model": "gpt-6-luna",
  "protocol": "Exact existing33-class instruction/taxonomy; batches8; adjudicate uncertain/out-of-taxonomy features; preserve disagreements and uncertainty without human review. No feature generation or applicability calls.",
  "label_policy": "Strict byte-for-byte description reuse only; no case normalization, negation stripping, qualifier removal or new categories."
}

This creates no new task judgments, reservations, API requests or spending authorization. Unresolved labels are never manufactured or filled from nearest phrases. Existing uncertain exact classifications remain uncertain.
