# Capacity x Exposure: Exploratory Single-Seed Pilot

Four primary cells; the same frozen ISC40 embeddings,12,434-context matrix, seed0, sampler, zero padding, Adam/loss, episodes and original external human tasks. No ISC retraining or new judgments.
128/400 exactly reproduces the existing checkpoint; longer runs preserve Adam and RNG.512/400 is reused from the512/1600 trajectory. See profile and prefix parity records.
All uncertainty is conditional on ONE model seed and resamples human items only. There is no population-level seed uncertainty or confirmatory significance claim. Human CV mappings are measurement-only.

| Cell | Induction mean r | Similarity mean r | Nonmonotonicity human-direction agreement |
|---|---:|---:|---:|
| d128_e0400 | 0.394 | 0.236 | 20.0% |
| d512_e0400 | 0.463 | 0.299 | 26.2% |
| d128_e1600 | 0.431 | 0.290 | 28.7% |
| d512_e1600 | 0.457 | 0.305 | 21.2% |

## Interpretation and Replication Decision

Inspect shared>=2 and original_eligible>=4 held-out query precision/recall, not singleton support fit alone. Singleton held-out query recall is undefined because no positive object remains after support exclusion; it is never encoded as zero. Fixed probes exclude padding and support from queries and use the same one- and requested-two-shot contexts across cells.
Capacity changes both hidden layers and the context-to-task head; exposure increases updates4x. No unique attribution to one component of capacity is possible. Representation comparisons use RDMs/logits, never aligned or averaged hidden coordinates. Projection/source-only-zero limitations are inherited unchanged.
Any apparent recovery is exploratory. A follow-up should replicate all four factorial cells using four paired seeds, then extend the same preregistered contrasts across remaining feature spaces. Do not launch that sweep automatically. If gains occur only in singleton support fit without shared-feature query or human-task recovery, that is not promising semantic generalization.
Original per-dataset measures, item-level predictions, item-bootstrap intervals and paired contrasts are in behavior/, statistics/, and all_behavior_items.csv.gz. Qualitative phenomena are separate per model and are not human observations.

No full sweep was launched.
