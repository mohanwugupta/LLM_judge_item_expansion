# ISC Discrepancy Ledger

Correction2026-11-22: the isolated audit in `ISC_CLEANROOM_AUDIT.md` found our
earlier missing-generator claim was wrong. Cell29contains the full71-repeat noise
procedure, which has now been executed. This correction intentionally changes
this document's hash: the older practical-review opt-in is therefore stale and
must not silently authorize training from its superseded rationale. Existing
scientific artifacts/checkpoints are unchanged.

Scope: ISC only. Historical replays, earlier model files, ISC-CI and Qwen labels
are preserved. On 2026-11-22 the investigator authorized practical replication
with documented limitations, not exact paper equivalence.

## Controllable Differences

Source locations below refer to `ISC-CI_LLM_validation/upstream/IntegratedSemanticsControl`.

| Discrepancy | Evidence and consequence | Resolution |
| --- | --- | --- |
| Main architecture and training | `models.py:129-166,236-255,293-325`: 64D sigmoid hub,16D task context,128D dependent layer, additive output paths, Adam.05,batch64,biased main constructor,fixed30epochs. | Native ISC executes original class, initialization and training method. Ten recorded seeds; original350objects/36tasks. No ISC-CI changes. |
| Full versus reduced human reference | Original has2541semantic plus355auxiliary outputs; adapted conditions have293objects,32Qwen semantic tasks and condition-specific outputs. | Keep full350-object reference distinct from reduced human/LLM conditions. |
| Dropped final feature ID | `data.py:142` slices before splitting;1532positive rows become all-zero targets. | Literal reference preserves historical targets. New conditions use complete targets, as authorized. Intentional correction, not exact-target replication. |
| Comparison architecture confound | `models.py:329-365`: comparison biases=False versus main biases=True. | v2 comparison matches main biases=True; unchanged complement targets,30epochs,10seeds. Preserve historical30/declared10 results. |
| Comparison schedule ambiguity | Notebook cell0 declares10epochs; cell15 omits argument, loader defaults30. Ten epochs underfit;30fit substantially better than released weights. | Explicit30epoch primary schedule, no behavioral epoch search. Report training fit. Equal epochs are not equal updates because comparison has roughly twice the rows. Historical duration unresolved. |
| Pretrained weights not frozen | `models.py:178-182` marks detached state-dict tensors, not live parameters. Literal fits changed all10non-task groups. | Freeze every pretrained parameter; optimizer sees only task-input columns. Verify protected tensors bitwise each epoch. |
| Size-context bias transfer | `models.py:184-189` takes one hidden bias scalar, overwrites only first2/5entries. | Copy entire16D task bias and source size column33; verify initial task activations within1e-6; freeze shared bias. |
| Amount of control | Literal task fits change whole network. | Explicit16trainable weights per cue:32for A5,80for E3. Original2/5cue structure. Repaired task-only experiment, not literal replay. |
| Metric RNG and epoch numbering | Five `train(epochs=1)` calls log ten points; split-half metric consumes minibatch RNG. | Save/restore metric RNG, independent metric seed, actual epochs0..5. |
| Distractor strengths | A5 full target+distractor; E3 generator.975; paper also mentions.9. | Keep source-specific strengths; no sweep to match behavior. |
| Task-learning convergence | E3 training cell uses size MAE<=.18; analyzed noisy table says.20. | Keep.18training-only target, declare200epoch safety cap and20epoch plateau guard before fitting. Report nonconvergence, do not tune human effects. |
| Sampling and loss scale | Native `models.py:236-255` permutes all rows each epoch and averages BCE over all2896outputs, including zeros, without positive weighting. Size stopping evaluates only two outputs. | Preserve source loss/sampling, expose true BCE/positive recall and stopping status. Reduced feature inventories change rows, negatives and update counts; equal epochs do not remove that intentional data difference. No human-outcome-driven reweighting. |
| Renamed triplet stimuli | Separator normalization resolves10of42names;32lexical aliases remain. | Versioned aliases with reasons/category checks. Broad/narrow qualifiers remain assumptions. Enumerate prybar/sweatshirt ambiguity (fourvariants), all234items; no prediction-based mapping selection. |
| Qwen taxonomy/metadata coverage | Approved32semantic tasks versus original33; verified auxiliary metadata for266/293objects. | Keep existing labels and verified metadata only. No relabeling here; full V4 ensembles deferred. |

## Unrecoverable Provenance

| Issue | Handling |
| --- | --- |
| Historical RNG/backend/package versions | Released indices are not known RNG seeds. Record our seeds/backend. Small differences may be stochastic, but this cannot explain away large control failures. |
| Manuscript fixed biases/stopping/13category outputs versus release trainable biases/fixed30/3coarse outputs | Released implementation is primary reference. Do not silently mix incompatible historical recipes. |
| Triplet178/234reported versus170/234saved | Report both; distinguish paper, saved predictions and newly reconstructed predictions. No stimulus exclusion. |
| Noisy71repeat E3 generation (corrected) | Cell29contains71noisy evaluations of one checkpoint, noise1.2for error/1.175for choices. It has now been executed in isolation and the main interaction recovered. Only historical RNG/checkpoint linkage to the saved table remains unresolved. The old missing-generator claim was our audit error. No noise fitted to human outcomes. |
| MDS/plotting/external embedding provenance | Retain supported RSA/hierarchy/size statistics. Unmatched MDS values remain excluded from replication claims; no geometry search. |
| Direct activity search versus released sigmoid cue-weight search | Manuscript pp61/64 describes backprop-to-activation with fixed weights. Released implementation optimizes cue columns through a sigmoid. The repair retains that bounded parameterization; it does not invent an unavailable direct-activity optimizer. |

## Decision Policy

The old full-paper gate stays false. New repairs and results live in
`ISC-CI_LLM_validation/artifacts/semantic_retraining_isc_remediation_v2_20261122`.
Practical readiness is a separate, scoped post-replication judgment, not
retroactively preregistered equivalence. Repaired controls answer a different
methodological question from the source replay. A disagreement is reported, not
used to change judgments, labels, thresholds, strengths or training schedules.

Primary evidence is the ten native original-human fits/core RSA plus source-data
statistical replay. No alternative-feature fits are automatically launched here.

## Completed Outcome

All70v2repair jobs completed and passed freezing/initialization integrity checks.
Core RSA remains close: independent.376618released/.367443fresh, dependent
.523999/.507949. Full triplets average about.652/.637across individual models,
below saved.7265and reported.7607even for released checkpoints. Mapping variants
are all retained. Structural identity audit finds only variant3one-to-one:
prybar=crowbar2,sweat shirt=sweater2, preserving automatic crowbar/sweater
matches. Variants0-2alias different names across trials, though no single trial
collapses distinct options. Prefer variant3on identity consistency, not accuracy;
keep others as sensitivity analyses. This post-run structural audit is not
preregistered. These results do not establish near-human similarity accuracy.

Bias-matched complement control remains different (.3842within/.6183across;
mean directional tail.00585). No epoch selection followed. Correctly frozen E3
fits plateau at MAE.2573released-base/.2579fresh-base;0/20reach.18. A5 geometry
is largely unchanged, unlike the literal all-network-learning replay. These are
documented unsuccessful control replications, not seed-level differences.

Source size-context activations are near sigmoid saturation (mean derivatives
.000576released/.003553fresh). This and the fixed direct hub-output path plausibly
constrain task-only learning. Freezing, transfer and RNG repairs co-occur; these
runs do not isolate a unique causal contribution. No compensatory learning-rate,
strength, noise, taxonomy or direct-activity-optimizer experiment was added.

Practical decision: proceed only with native feature-space/core-representation
comparisons, carrying these exclusions. Do not claim full-paper/control or
near-human behavioral replication. `--accept-documented-isc-limitations` makes
this narrower scope explicit and checks the versioned review before native
training; default full-paper guard remains strict. No alternative fit was
automatically launched. See the new versioned results report for exact tables.
