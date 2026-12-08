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
