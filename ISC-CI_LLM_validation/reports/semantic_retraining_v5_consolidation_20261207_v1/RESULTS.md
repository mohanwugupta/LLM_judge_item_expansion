# Provisional V5: Automated Full-Domain Consolidation Comparison

350 objects,7000 V3.1-B responses,20 replicate slots/object. All source data and previous results unchanged. No paid APIs, human review or ISC training. New matrices are provisional experimental outputs, not production feature norms.
## Original Code Audit

Reused iscci_validation/consolidation.py without editing it: phrase profiles, nearest-neighbor edges(k128), UnionFind, pairwise complete-link tests, assignments, cluster counts and original-cutoff sensitivity. All15145 cached MiniLM embeddings reused in phrase-sorted order.
Original lexical_signature strips modality/frequency and unconditionally unions lexical matches, bypassing embedding/profile/all-pair checks. Raw literal proposals are preserved for audit, NOT exported as a safe training matrix. The original_procedure_safe condition automatically splits proposals failing the common polarity/modality/qualifier/quantity/part-scope/substantive-qualifier checks. This necessary adaptation is not exact literal-release behavior.
strict_profile_085_050 additionally enforces cosine>=.85 and profile>=.50 for EVERY member pair, without the original lexical exception. Compare it with embedding_085 to isolate the profile constraint. Embedding-only ablations enforce all-pair cosine plus the same conservative guards; no profile requirement or unconditional lexical unions. NLI candidates use cosine>=.80; all member pairs must independently pass both-direction entailment>=.90 and guards. No transitive chaining or unchecked cluster extension.

## Primary Presence-Matrix Results

| Condition | Features | Singleton fraction | Density | Cross-object shared-pair fraction | Human350 RDM Spearman |
|---|---:|---:|---:|---:|---:|
| unchanged | 15,145 | 84.3% | 0.0040 | 18.9% | 0.361 |
| original_procedure_safe | 12,896 | 82.5% | 0.0041 | 20.4% | 0.372 |
| strict_profile_085_050 | 13,324 | 83.2% | 0.0041 | 19.0% | 0.362 |
| embedding_080 | 11,369 | 77.4% | 0.0045 | 21.4% | 0.382 |
| embedding_085 | 12,434 | 80.1% | 0.0043 | 20.7% | 0.377 |
| embedding_090 | 13,456 | 81.9% | 0.0041 | 19.7% | 0.371 |
| embedding_095 | 14,374 | 83.2% | 0.0040 | 19.1% | 0.363 |
| bidirectional_nli | 12,339 | 80.3% | 0.0043 | 20.5% | 0.372 |

Primary matrices use any participant mention (count>0), matching the existing full-domain inventory; no prevalence cutoff is applied. Secondary count>3 participant metrics and count>3/object>3 original-filter matrices are separate and never selected using human agreement.

## Profile-Gate Hypothesis

{
  "nli_accepted_embedding085_pairs": 3180,
  "nli_accepted_below_profile050": 1258,
  "nli_accepted_zero_profile": 901,
  "nonlexical_nli_pairs": 1895,
  "nonlexical_nli_below_profile050": 792,
  "nonlexical_nli_zero_profile": 616
}
These are model-verified pair opportunities, not human-validated equivalence labels. Whole-matrix differences must be read alongside the pair evidence; greedy complete-link competition and original lexical exceptions affect which clusters form.

## Representative Merged Clusters

### unchanged


### original_procedure_safe

- Small: 2 descriptions /59 objects; is small || Small
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Has a handle: 3 descriptions /35 objects; a handle || handle || Has a handle
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- Has wings: 2 descriptions /30 objects; Has wings || wings

### strict_profile_085_050

- A bird: 2 descriptions /26 objects; A bird || Bird
- Long tail: 2 descriptions /18 objects; A long tail || Long tail
- musical instrument: 2 descriptions /17 objects; A musical instrument || musical instrument
- round shape: 2 descriptions /12 objects; round shape || round-shaped
- insect: 2 descriptions /12 objects; An insect || insect

### embedding_080

- Small: 3 descriptions /59 objects; is small || Small || Tiny
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Often made of metal: 2 descriptions /42 objects; Often made of metal || Often made of steel
- Made of metal: 2 descriptions /34 objects; Made of metal || made of steel
- Round: 2 descriptions /33 objects; Round || roundish

### embedding_085

- Small: 2 descriptions /58 objects; Small || Tiny
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Often made of metal: 2 descriptions /42 objects; Often made of metal || Often made of steel
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- Usually made of metal: 2 descriptions /29 objects; Usually made of metal || Usually made of steel

### embedding_090

- Small: 2 descriptions /58 objects; Small || Tiny
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Lays eggs: 2 descriptions /26 objects; Laid eggs || Lays eggs
- Has a long tail: 2 descriptions /19 objects; has a big tail || Has a long tail
- Long tail: 2 descriptions /18 objects; A long tail || Long tail

### embedding_095

- musical instrument: 2 descriptions /17 objects; A musical instrument || musical instrument
- Found in a kitchen: 2 descriptions /14 objects; Found in a kitchen || Found in the kitchen
- round shape: 2 descriptions /12 objects; round shape || roundish shape
- insect: 2 descriptions /12 objects; An insect || insect
- Lives in water: 2 descriptions /11 objects; Lives in water || lives on water

### bidirectional_nli

- Small: 3 descriptions /59 objects; is small || Small || Tiny
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- Lays eggs: 2 descriptions /26 objects; Laid eggs || Lays eggs
- A bird: 2 descriptions /26 objects; A bird || Bird

## Provenance and Limitations

Participant counts use the original response/object/cluster deduplication routine and are independently cross-checked by participant-slot/object/cluster. Every raw mention is retained with its original unit_id, feature_id, text, replicate/model and counted_once indicator. Replicate slots are simulated participant identifiers, not evidence of persistent human-like agents across objects. No new applicability judgments are invented.
The human reference is the original350x2541 binary semantic matrix reconstructed with the existing approved full-target parser; auxiliary dimensions are excluded. Object identities/order are checked exactly. This is raw feature-RDM agreement, not trained semantic activations, ISC-CI behavior or new human similarity ratings. Descriptive correlations are not statistical equivalence or causal improvement; larger/shared inventories can alter geometry mechanically.
NLI uses the pinned cross-encoder/nli-deberta-v3-small model with explicit softmax over contradiction/entailment/neutral. A one-time public model download was explicitly authorized; all inference is local/offline with no training. Raw fragmentary feature descriptions remain out-of-domain for sentence NLI; automated entailment and lexical guards are imperfect and may under/overmerge. Embedding-only outputs remain heuristic ablations, not verified equivalences. All thresholds were fixed before human RDM scoring.
Model source: https://huggingface.co/cross-encoder/nli-deberta-v3-small . Frozen model hashes, bidirectional probabilities, guard-rejected candidates and decisions are saved under nli/. No human-review dependency or automatic downstream training.

Reproduce: `.venv/bin/python ISC-CI_LLM_validation/v5_consolidation_comparison.py`
