# Encoder Diagnostic Training Decisions

Study: `semantic_retraining_encoder_diagnostics_20261103`.
The machine-readable immutable decision record is `training_decisions.json`.

## Source Findings Before New Training

The original nonmonotonicity task compares raw argument logits. It does not use
LCA or a fitted choice probability. All80 pairs share a conclusion, with two
premises versus one premise plus zero padding. Native choices already reverse
between released/reconstructed and new encoders. New models have substantial
context/dependent-representation changes, not an inactive context pathway.
Their sigmoid hubs have higher mean activation and higher mean pairwise cosine.

Per-unit readout and ReLU endpoint-gate decompositions are within-model algebra,
not aligned neurons or unique causal attributions. Both endpoint anchors are
reported to avoid choosing the anchor that makes an explanation look strongest.

## Fixed Small Design

- A0: reuse existing four converged human293/385/32 encoders and matched downstream models.
- A3: restore original `biases=True`, including original bias initialization.
- A2: add original-style size/category/naming targets for verified266 objects only.
- A2 shuffled control: same35-task/683-output graph and exact pattern pool; jointly
  shuffle size/category labels using fixed20261103 permutation, retain naming.
- A0 exposure control: original32-task/385-output graph, fresh training for the
  primary A2 seed's training-only convergence epoch count.

Four paired seeds0-3 for every new condition; same Adam.01/batch64/maximum-error.1
semantic protocol and original400-epoch downstream protocol. Controls use a fixed
epoch count determined by A2 training, never by human behavioral performance.
All complete conditions/seeds are evaluated; none are selected for recovery.

## Exposure and Remaining Confounds

A2 introduces two size outputs, three broad category outputs, and293 name slots.
Only266 verified objects have auxiliary patterns; remaining27 get no invented
metadata targets. Naming is an additional object-identity supervision signal.
No original350 semantic associations replace the frozen385 semantic features.

Joint dense BCE adds cross-task negative cells and dilutes per-cell semantic loss
relative to A0. The shuffled control matches capacity, objective, target density,
pattern order, optimizer-update count and exposure at the primary A2 epoch budget.
It retains identity supervision and tests size/category alignment, not all
auxiliary supervision versus none. Different convergence remains reported.
The A0 exposure control matches semantic-pattern repetitions only, not extra
head capacity, auxiliary gradients or total updates. These limitations prohibit
attributing any improvement solely to an unqualified auxiliary-task effect.

Bias restoration changes both trainable bias parameters and their initialization
(including the direct-output bias). Paired seeds do not imply identical initial
weight tensors when parameter allocations differ. Original graph/update parity
is covered by existing tests for both bias configurations.

## Explicitly Blocked

A1 full33-class restoration needs independently reviewed, behavior-blinded feature
assignments. Associated object is known, but its current feature membership is
not. No labels are invented and no LLM judgments are generated. No combinations,
factorial sweep, normalization/LCA fitting, inventory expansion to350 or behavioral
hyperparameter selection are authorized in this study.

The investigator explicitly approved verified-metadata-only auxiliary training.
All prior scientific artifacts remain read-only. Any later reviewed33 experiment
requires a new taxonomy version, mappings and output namespace.

## Exploratory Historical-Schedule Reference

After the primary ablations, existing fixed30 human encoders were found to have
original-like mean activation (.268-.300) and cosine (.432-.461), unlike the
converged encoders. Before any downstream behavior for this reference existed,
`schedule_probe_decision.json` froze an exploratory reuse of all four existing
checkpoints. Source verification requires identical matrix, feature-task/pair,
taxonomy/classification hashes, architecture and object ordering to A0.

This adds four fresh downstream fits and **zero** semantic fits. It tests the
existing .05/fixed30 optimization bundle against .01/convergence, not isolated
learning rate or isolated convergence. The old fixed30 models remain explicitly
nonconverged and are not promoted to production. This secondary probe is
geometry-motivated and exploratory, not a retroactive primary preregistration,
a behavioral hyperparameter sweep, or a best-seed choice.

## Independent Support-Count Diagnostic

`count_probe_rule.json` fixes a read-only estimator before it is computed:
use the existing1317 representation-probe supports and293 queries, exclude
queries present in either support slot, and calculate each model's mean singleton
minus mean pair logit. No human ratings or original nonmonotonicity outcomes
enter this estimator. Subtracting that baseline from native margins is an
explicitly non-native sensitivity analysis, not a new behavioral score, fitted
LCA calibration, or a claim of restored human behavior. Primary scores/choices
and all model weights remain unchanged.
