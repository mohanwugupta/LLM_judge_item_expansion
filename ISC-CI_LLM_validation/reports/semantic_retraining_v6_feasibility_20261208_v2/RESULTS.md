# V6 Semantic Feature Completion: Offline Cost and Feasibility

No paid API calls, matrix edits, budget changes, or ISC/ISC-CI training. Costs are forecasts, not measured provider usage.

## Inventory and Coverage

All350 original object IDs/names retained. V5 aliases and original member provenance are preserved. Missing generation is unknown, not negative. Only explicit completed score=0/no-audit source judgments count as negatives; consolidated negatives require every member negative. Existing generated positives and conflicting negative evidence are retained separately, not silently resolved.

## Selected Comparisons (One Initial Judge)

| Inventory | Method | Scope / k | Batch | New cells | Coverage | Initial requests | Expected USD | Upper USD |
|---|---|---|---|---:|---:|---:|---:|---:|
| v3_1_B | A | 5 | 25 | 87,692 | 1.7% | 3,680 | $3.33 | $22.87 |
| v3_1_B | A | 5 | 25 | 1,602 | 0.0% | 348 | $0.15 | $1.37 |
| v3_1_B | A | 10 | 25 | 169,206 | 3.2% | 6,934 | $6.37 | $43.59 |
| v3_1_B | A | 10 | 25 | 2,483 | 0.0% | 350 | $0.18 | $1.48 |
| v3_1_B | A | 20 | 25 | 326,662 | 6.2% | 13,241 | $12.25 | $83.73 |
| v3_1_B | A | 20 | 25 | 3,836 | 0.1% | 350 | $0.22 | $1.63 |
| v3_1_B | A | 50 | 25 | 805,020 | 15.2% | 32,374 | $30.08 | $205.41 |
| v3_1_B | A | 50 | 25 | 9,094 | 0.2% | 534 | $0.39 | $2.87 |
| v3_1_B | B | all | 350 | 5,279,757 | 100.0% | 15,145 | $158.02 | $991.75 |
| v3_1_B | B | all | 25 | 5,279,757 | 100.0% | 212,030 | $246.72 | $1647.65 |
| v3_1_B | B | all | 50 | 5,279,757 | 100.0% | 106,015 | $199.21 | $1294.46 |
| v3_1_B | B | all | 100 | 5,279,757 | 100.0% | 60,580 | $178.62 | $1143.14 |
| v3_1_B | B | all | category | 5,279,757 | 100.0% | 196,885 | $239.94 | $1597.20 |
| v3_1_B | B | ge2 | 350 | 821,980 | 15.6% | 2,372 | $24.75 | $155.32 |
| v3_1_B | B | ge2 | 25 | 821,980 | 15.6% | 33,208 | $38.63 | $257.99 |
| v3_1_B | B | ge2 | 50 | 821,980 | 15.6% | 16,604 | $31.20 | $202.70 |
| v3_1_B | B | ge2 | 100 | 821,980 | 15.6% | 9,488 | $27.97 | $179.02 |
| v3_1_B | B | ge2 | category | 821,980 | 15.6% | 30,836 | $37.57 | $250.09 |
| v3_1_B | B | ge4 | 350 | 205,095 | 3.9% | 598 | $6.24 | $39.16 |
| v3_1_B | B | ge4 | 25 | 205,095 | 3.9% | 8,372 | $9.74 | $65.03 |
| v3_1_B | B | ge4 | 50 | 205,095 | 3.9% | 4,186 | $7.86 | $51.10 |
| v3_1_B | B | ge4 | 100 | 205,095 | 3.9% | 2,392 | $7.05 | $45.13 |
| v3_1_B | B | ge4 | category | 205,095 | 3.9% | 7,774 | $9.47 | $63.04 |
| v3_1_B | B | pilot100 | 350 | 34,454 | 0.7% | 100 | $1.04 | $6.55 |
| v3_1_B | B | pilot100 | 25 | 34,454 | 0.7% | 1,400 | $1.63 | $10.88 |
| v3_1_B | B | pilot100 | 50 | 34,454 | 0.7% | 700 | $1.32 | $8.55 |
| v3_1_B | B | pilot100 | 100 | 34,454 | 0.7% | 400 | $1.18 | $7.55 |
| v3_1_B | B | pilot100 | category | 34,454 | 0.7% | 1,300 | $1.58 | $10.54 |
| bidirectional_nli | A | 5 | 25 | 77,097 | 1.7% | 3,255 | $2.97 | $20.42 |
| bidirectional_nli | A | 5 | 25 | 1,712 | 0.0% | 346 | $0.16 | $1.39 |
| bidirectional_nli | A | 10 | 25 | 147,384 | 3.3% | 6,063 | $5.62 | $38.49 |
| bidirectional_nli | A | 10 | 25 | 2,595 | 0.1% | 349 | $0.19 | $1.51 |
| bidirectional_nli | A | 20 | 25 | 281,077 | 6.3% | 11,404 | $10.65 | $72.85 |
| bidirectional_nli | A | 20 | 25 | 3,769 | 0.1% | 350 | $0.22 | $1.66 |
| bidirectional_nli | A | 50 | 25 | 690,432 | 15.6% | 27,781 | $26.07 | $178.09 |
| bidirectional_nli | A | 50 | 25 | 9,329 | 0.2% | 567 | $0.42 | $3.07 |
| bidirectional_nli | B | all | 350 | 4,431,460 | 100.0% | 12,715 | $132.67 | $832.66 |
| bidirectional_nli | B | all | 25 | 4,431,460 | 100.0% | 178,010 | $207.19 | $1383.70 |
| bidirectional_nli | B | all | 50 | 4,431,460 | 100.0% | 89,005 | $167.27 | $1086.97 |
| bidirectional_nli | B | all | 100 | 4,431,460 | 100.0% | 50,860 | $149.97 | $959.84 |
| bidirectional_nli | B | all | category | 4,431,460 | 100.0% | 165,295 | $201.49 | $1341.31 |
| bidirectional_nli | B | ge2 | 350 | 834,317 | 18.8% | 2,408 | $25.13 | $157.70 |
| bidirectional_nli | B | ge2 | 25 | 834,317 | 18.8% | 33,712 | $39.25 | $262.12 |
| bidirectional_nli | B | ge2 | 50 | 834,317 | 18.8% | 16,856 | $31.68 | $205.89 |
| bidirectional_nli | B | ge2 | 100 | 834,317 | 18.8% | 9,632 | $28.41 | $181.80 |
| bidirectional_nli | B | ge2 | category | 834,317 | 18.8% | 31,304 | $38.17 | $254.08 |
| bidirectional_nli | B | ge4 | 350 | 212,558 | 4.8% | 620 | $6.47 | $40.60 |
| bidirectional_nli | B | ge4 | 25 | 212,558 | 4.8% | 8,680 | $10.11 | $67.49 |
| bidirectional_nli | B | ge4 | 50 | 212,558 | 4.8% | 4,340 | $8.16 | $53.01 |
| bidirectional_nli | B | ge4 | 100 | 212,558 | 4.8% | 2,480 | $7.31 | $46.81 |
| bidirectional_nli | B | ge4 | category | 212,558 | 4.8% | 8,060 | $9.83 | $65.42 |
| bidirectional_nli | B | pilot100 | 350 | 34,444 | 0.8% | 100 | $1.04 | $6.55 |
| bidirectional_nli | B | pilot100 | 25 | 34,444 | 0.8% | 1,400 | $1.63 | $10.88 |
| bidirectional_nli | B | pilot100 | 50 | 34,444 | 0.8% | 700 | $1.32 | $8.55 |
| bidirectional_nli | B | pilot100 | 100 | 34,444 | 0.8% | 400 | $1.18 | $7.55 |
| bidirectional_nli | B | pilot100 | category | 34,444 | 0.8% | 1,300 | $1.58 | $10.55 |

Every requested batching,scope,inventory,k,embedding view and one/three-judge configuration is in cost_coverage.csv. A rows exclude known cells; B rows include full requested objects (including known cells), and coverage counts only distinct eligible missing cells. Repeated judges never multiply unique coverage.

## Accounting and Limits

Read-only shared ledger: cap $87.81508975, settled $84.08609187, uncertain reserved $0.08752538, remaining $3.64147250. No new spending authorization.
Official Luna pricing checked 2026-12-08: standard input .10/M,cache write .125/M,cached input .01/M,output .50/M. Use existing conservative .125/M input and .50/M output; no cache or Batch discounts. Source: https://developers.openai.com/api/docs/models/gpt-6-luna . Reverify before any future production.
Input and output token estimates use cached GPT2 on the proposed actual payload/schema, NOT the Luna tokenizer. Provider token counting was not called. Exact byte bounds reuse existing count_payload. Synthetic all-uncertain outputs are token fixtures, not model judgments. Expected reasoning256/request and upper1024/request are assumptions. Output caps scale with batch size; the old700-token judgment cap is NOT sufficient for the larger structured lists.
Expected total includes .20 disputed/uncertain probability per cell, full-request escalation with probability1-(.8)^n, plus2% retries for primary and adjudication. Cell independence is an unverified scenario: correlated-cell lower/upper event bounds differ. Worst case escalates every batch and retries each phase once, preserving uncertain charges. Upper cost is conditional on enforcing these finite output/retry caps, not an unconditional service guarantee.
Full350 and category batches can exceed the old16000-token controller ceiling: see estimated and byte-bound over-limit columns. Byte bounds are conservative, not exact provider counts. Model context capacity does not override local controller limits. Structured-output enum/schema compatibility, exact provider counts, finish reasons and complete ID coverage must pass a separately authorized smoke test.

## Pilot and Scale Recommendations

V6-A: begin with k5 and25 features/request using original name+category embeddings; compare a fixed name-only retrieval sensitivity. Use a deterministic100-feature prevalence-stratified subset of the candidate pool before scaling. Candidate counts are opportunities, not expected positives, and category errors can misdirect retrieval.
V6-B: use the saved100-feature prevalence-stratified pilot,50 objects/request,three fresh initial judgments only if separately budget-authorized. First validate all350 labels against an alternate object order and smaller batches on overlapping pilot cells; list-wise interference, category batching and correlated repeated judgments are unresolved risks. Do not assume lower cost means equivalence to atomic judging.
Conditional scaling: V6-A k10-20 with25 features/request is the targeted option; V6-B50-object batches and prevalence>=2 is the broader shared-feature option. Full-inventory B buys maximal eligible coverage but may be expensive. These are engineering starting points, not empirically optimal thresholds. Choose only after paid-pilot validity/uncertainty/positive-yield measures are separately authorized and obtained.

## Reproduction and Provenance

Run .venv/bin/python ISC-CI_LLM_validation/v6_completion_feasibility.py with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1. Cached MiniLM revision and object embedding texts/hashes are saved; name/category retrieval never uses human judgments or human-trained embeddings. Neighbor arrays are directed, exclude self, use stable ties; candidate NPZs are deduplicated packed masks indexed by saved inventory IDs and original objects. No features are merged or scientific matrices changed.
Prompt files are configs/v6_neighbor_completion_prompt.txt, v6_feature_first_prompt.txt and v6_adjudication_prompt.txt. Full example Responses payloads, synthetic outputs and response schemas are saved. Missing/duplicate IDs are errors; omission is never negative. All source/output hashes, original/automated identity metadata, pilot feature IDs, read-only ledger snapshots, local timings and peak RSS are preserved.
