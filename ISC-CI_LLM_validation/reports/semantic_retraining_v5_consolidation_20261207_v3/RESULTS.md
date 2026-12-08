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
| original_procedure_safe | 13,135 | 82.8% | 0.0041 | 20.4% | 0.372 |
| strict_profile_085_050 | 13,591 | 83.5% | 0.0040 | 19.0% | 0.362 |
| embedding_080 | 12,096 | 79.4% | 0.0043 | 20.7% | 0.375 |
| embedding_085 | 12,873 | 81.3% | 0.0042 | 20.3% | 0.372 |
| embedding_090 | 13,719 | 82.5% | 0.0041 | 19.6% | 0.370 |
| embedding_095 | 14,512 | 83.5% | 0.0040 | 19.0% | 0.362 |
| bidirectional_nli | 12,715 | 81.1% | 0.0042 | 20.3% | 0.372 |

Primary matrices use any participant mention (count>0), matching the existing full-domain inventory; no prevalence cutoff is applied. Secondary count>3 participant metrics and count>3/object>3 original-filter matrices are separate and never selected using human agreement.

## Profile-Gate Hypothesis

{
  "nli_accepted_embedding085_pairs": 2591,
  "nli_accepted_below_profile050": 967,
  "nli_accepted_zero_profile": 680,
  "nonlexical_nli_pairs": 1326,
  "nonlexical_nli_below_profile050": 507,
  "nonlexical_nli_zero_profile": 399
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

- Small: 2 descriptions /59 objects; is small || Small
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- A bird: 3 descriptions /26 objects; A bird || Bird || Is a bird
- Loud: 2 descriptions /25 objects; is loud || Loud

### embedding_085

- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- A bird: 2 descriptions /26 objects; A bird || Bird
- Green: 2 descriptions /25 objects; Green || is green
- Comes in many colors: 2 descriptions /24 objects; come in many colors || Comes in many colors

### embedding_090

- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Long tail: 2 descriptions /18 objects; A long tail || Long tail
- musical instrument: 2 descriptions /17 objects; A musical instrument || musical instrument
- Makes a loud noise: 2 descriptions /16 objects; Makes a loud noise || Makes a loud sound
- Made of fabric: 2 descriptions /16 objects; Made from fabric || Made of fabric

### embedding_095

- musical instrument: 2 descriptions /17 objects; A musical instrument || musical instrument
- Found in a kitchen: 2 descriptions /14 objects; Found in a kitchen || Found in the kitchen
- insect: 2 descriptions /12 objects; An insect || insect
- Often found in gardens: 2 descriptions /11 objects; is often found in gardens || Often found in gardens
- Often found in a kitchen: 2 descriptions /10 objects; Often found in a kitchen || often found in the kitchen

### bidirectional_nli

- Small: 2 descriptions /59 objects; is small || Small
- Comes in different sizes: 2 descriptions /52 objects; Come in different sizes || Comes in different sizes
- Comes in different colors: 2 descriptions /32 objects; Come in different colors || Comes in different colors
- A bird: 2 descriptions /26 objects; A bird || Bird
- Loud: 2 descriptions /25 objects; is loud || Loud

## Provenance and Limitations

Participant counts use the original response/object/cluster deduplication routine and are independently cross-checked by participant-slot/object/cluster. Every raw mention is retained with its original unit_id, feature_id, text, replicate/model and counted_once indicator. Replicate slots are simulated participant identifiers, not evidence of persistent human-like agents across objects. No new applicability judgments are invented.
The human reference is the original350x2541 binary semantic matrix reconstructed with the existing approved full-target parser; auxiliary dimensions are excluded. Object identities/order are checked exactly. This is raw feature-RDM agreement, not trained semantic activations, ISC-CI behavior or new human similarity ratings. Descriptive correlations are not statistical equivalence or causal improvement; larger/shared inventories can alter geometry mechanically.
NLI uses the pinned cross-encoder/nli-deberta-v3-small model with explicit softmax over contradiction/entailment/neutral. A one-time public model download was explicitly authorized; all inference is local/offline with no training. Raw fragmentary feature descriptions remain out-of-domain for sentence NLI; automated entailment and lexical guards are imperfect and may under/overmerge. Embedding-only outputs remain heuristic ablations, not verified equivalences. All thresholds were fixed before human RDM scoring.
Model source: https://huggingface.co/cross-encoder/nli-deberta-v3-small . Frozen model hashes, bidirectional probabilities, guard-rejected candidates and decisions are saved under nli/. No human-review dependency or automatic downstream training.

Reproduce: `.venv/bin/python ISC-CI_LLM_validation/v5_consolidation_comparison.py`
