# Original ISC -> ISC-CI Pipeline Audit

Date: 2026-11-03. Scope: source inspection, saved-checkpoint provenance, and
already completed results only. No model was trained, no model forward pass or
behavioral simulation was run, and no scientific code/configuration was edited.
The numerical findings below are existing results unless explicitly identified
as this audit's static checkpoint inspection.

## 1. Answer to the Central Question

**The strongest supported explanation is a change in what the semantic hubs
encode and how a fresh ISC-CI network learns to use those hubs under a
support-count-sensitive training objective. It is not a newly introduced
padding/averaging bug, an inactive context pathway, or an LCA choice artifact.**

The original transfer is not "train ISC on the same 385 human features and then
train ISC-CI." The evidence instead supports:

```text
Original 350-object / 2,896-output ISC environment
    -> sigmoid hubs from released ISC model 0
    -> a 293-row selection/reuse of those hubs, plus a zero row
    -> fresh context inference, integration, and readout in ISC-CI
    -> downstream episodes from 385 retained human feature contexts
```

Our new human pipeline learns the hubs themselves from those much narrower
385 features, grouped into a reconstructed taxonomy, with different targets,
object identities, optimization and no auxiliary tasks. Only the second-stage
human feature matrix is matched to the released model. Calling both conditions
"human-trained" conceals this large difference in semantic learning.

For every nonmonotonicity item, argument 1 is `[a,b] -> q` and argument 2 is
`[a,zero] -> q`. Both implementations average two slots. Removing premise `b`
therefore removes **half of its entire positive sigmoid embedding**, not just
its semantic deviation from an average object. The downstream loss also treats
the zero-padded support slot as a supervised negative. This creates a shared
route for support count to affect context inference and argument scores.

The existing independent probe finds a stronger generic singleton disadvantage
in the new human model. However, the released model also has a generic singleton
disadvantage: its task-specific contextual effects overcome that disadvantage,
whereas the new model's do not. **Count bias alone is insufficient.** The likely
proximal account is the interaction between count-sensitive context input and
different learned content-sensitive integration/readout. Which particular
pretraining change produces that interaction remains unisolated.

## 2. Source Identity and Evidence Limits

Local, tracked upstream files were inspected at these revisions:

- [Original ISC, `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`](https://github.com/tylergiallanza/IntegratedSemanticsControl/tree/4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0).
- [Original ISC-CI, `29e1c672215b8cbe3dc6bfbfd1d414fbf8915d14`](https://github.com/tylergiallanza/IntegratedSemanticsControlContextInference/tree/29e1c672215b8cbe3dc6bfbfd1d414fbf8915d14).

These are the pinned local sources used in the completed studies, not a claim
that GitHub HEAD was fetched or revalidated. Web retrieval of the ISC-CI pages
was unavailable; the local git trees and tracked source were available. Neither
tracked upstream working tree has source modifications; ISC-CI has an existing
untracked `__pycache__/` directory, not an alternative training implementation.
The separately modified sibling false-memory repository is not treated as the
authoritative original ISC-CI source.

Path abbreviations throughout this audit:

| Prefix | Repository-relative directory |
| --- | --- |
| `ISC/` | `ISC-CI_LLM_validation/upstream/IntegratedSemanticsControl/` |
| `CI/` | `ISC-CI_LLM_validation/upstream/IntegratedSemanticsControlContextInference/` |
| `NEW/` | `ISC-CI_LLM_validation/semantic_retraining/` |
| `EVAL/` | `ISC-CI_LLM_validation/iscci_validation/` |
| `DIAG/` | `ISC-CI_LLM_validation/artifacts/semantic_retraining_encoder_diagnostics_20261103/` |
| `STUDY/` | `ISC-CI_LLM_validation/artifacts/semantic_retraining_human_behavior_20261103/` |

Line numbers refer to these inspected files. Notebook references give zero-based
cell numbers and physical JSON source lines; saved plot/output text is not code.

**Important release gap:** the ISC-CI git tree contains model/data classes,
analysis notebooks, loaders and checkpoints, but no launcher showing the original
ISC-to-ISC-CI mapping, embedding replacement/freezing, or complete fit invocation.
`CI/utils.py:80-94`, `load_cico_model`, only restores a checkpoint. The constructor
at `CI/models.py:42-50` creates a random embedding and optimizer; by itself it
does not demonstrate how the released pretrained table was installed or frozen.
Those details must not be invented from a constructor or from stale metadata.

## 3. New Provenance Finding: The Released Table Is ISC Model 0

This audit inspected saved tensors, without constructing or evaluating models.
For each original ISC checkpoint, its object hub table is given by the source's
closed-form extraction:

```python
# ISC/models.py:192-194, 275-279; equivalent for saved one-hot object columns:
hub_table = torch.sigmoid(item_input_to_hub_weights.weight.T
                          + item_input_to_hub_weights.bias)
```

Compared with `CI/models/1and2shot_isc-seed0.pt`'s saved
`state_dict["input_to_independent.weight"]`, excluding its final zero row:

- Every one of the 293 rows has exactly one matching original model-0 object
  row at maximum-coordinate absolute tolerance `1e-6`.
- Worst matched error is `1.1920928955078125e-7`, consistent with CPU/device
  sigmoid rounding. This is numerical agreement, not bitwise identity.
- All 266 independently verified name/category crosswalk rows match exactly the
  same source indices recovered from the tensor comparison.
- Under those verified mappings, other original ISC models 1-9 have maximum
  coordinate differences approximately `.987-.995`; model 0 is distinctive.
- The 293 rows use **280 distinct model-0 source rows**: 13 source rows are reused.
  Direct comparison of the saved real rows confirms 13 bit-identical pairs and
  280 distinct vectors, not just approximate nearest-neighbor matches.
- All four released ISC-CI seeds contain a bit-identical full `294 x 64` embedding
  tensor, with a genuinely zero last row. SHA-256 of its contiguous float32 tensor
  bytes is `7335d1b67174e0360a1498b7b9a4c269d96ad47e03c24e20dc3ca0d49eb2243d`.

The existing geometry result independently supports this identification:
`DIAG/geometry/activation_geometry.csv`, source
`released_isc350_common266`, seed 0, has RDM Spearman approximately
`.999999999998` against the released 293 table.

Here "model 0" identifies the released checkpoint filename, not a recovered
historical RNG seed; the original ISC state dictionary does not record that seed.

**Interpretation:** released downstream seeds are not independent pretrained ISC
seeds. They share one original semantic solution. Our four human conditions
contain four independently trained semantic solutions as well as four downstream
fits. This affects uncertainty and replication expectations, but does not explain
away the consistent direction difference.

### 3.1 Reused Rows and Unverified Object Semantics

The following table records tensor provenance, **not new approved metadata
assignments**. Source indices are zero-based rows of `ISC/data/leuven_size.csv`.

| Current names sharing a hub | Original model-0 row | Original name |
| --- | ---: | --- |
| plaice; sole | 38 | plaice |
| viper; cobra | 50 | cobra |
| stove; oven | 230 | oven |
| percolator; electric kettle | 241 | electric_kettle |
| bowl; bow | 303 | bowl, labeled weapon in original metadata |
| pot; wok | 243 | wok |
| hat; beanie | 277 | hat |
| suit; bathing suit | 300 | bathing_suit |
| sweater; pullover | 295 | sweater |
| scooter; kick scooter | 322 | scooter |
| motorbike; motorcycle | 323 | motorbike |
| knuckle dusters; dagger | 304 | dagger |
| clamp; tongs | 208 | tongs |

Some reuse may be intentional synonym handling; some is semantically questionable.
The original mapping script is missing, so these cannot all be called programmer
errors. In particular, the weapon-category `bowl` name itself may reflect an older
translation/name inconsistency. The computation nevertheless collapses these
current identities before ISC-CI training; our new object-specific hubs do not
force that collapse. Uniform feature sampling over current names then sees
occasionally identical input vectors with different human feature labels.

The tensor-identifiable source rows for the other previously unverified names
include `grasshopper -> grashopper`, `tracksuit -> jogging`,
`bass guitar -> bass(guitar)`, `double bass -> contrabass`, `recorder -> flute2`,
`pan flute -> panpipe`, `van -> delivery_van`, `machine gun -> machinegun`,
`double barrelled shotgun -> doublegun`, `axe -> axe`,
`adjustable spanner -> spanner`, `oilcan -> oil_can`, and `rope -> rope`.
These numerical matches do not resolve category conflicts or authorize new
auxiliary labels. The approved 266-object crosswalk remains unchanged.

This cannot be the sole explanation restricted to problematic test objects:
the existing all-roles-verified 75/80-item sensitivity already gives released
preference `.790` versus new human `.2933`. Global training effects of reused
rows remain possible because all objects participate in downstream episodes.

## 4. Complete Training Pipeline and Discrepancies

### 4.1 Inventory, Parsing and Targets

| Component | Original ISC | Current human ISC |
| --- | --- | --- |
| Object inputs | 350 named objects | 293 current objects |
| Semantic outputs | 2,541 | 385 retained features, 8,056 positive associations |
| Additional outputs | 2 size + 3 category + 350 naming | None in A0 |
| Total outputs | 2,896 | 385 |
| Task inputs | 33 semantic + 3 auxiliary | 32 reconstructed semantic IDs; 29 active |
| Training rows/epoch | 6,007 semantic + 1,050 auxiliary = 7,057 | 3,372 positive object-task pairs |
| Targets | Explicit `.ex` lists, with released parsing defect | Full matrix-native task-gated vector |

**Exact sources:** `ISC/data.py`, `make_training_data:11-35`,
`load_leuven:113-175`, `make_input:248-261`; `NEW/original_isc.py`,
`original_dataset:71-131`; `NEW/training_adapter.py`,
`TaskDataset.__init__:28-68`, `targets:93-103`; `NEW/provisional.py`,
`train_one:182-209`; current human seed-0 `exposure.json` in the converged arm.

Original targets are all-zero across outputs except the positive list for the
current object/task. Auxiliary tasks are added explicitly:

```python
# ISC/data.py:162-169, load_leuven
size_out = [2542] if size else [2541]
cat_out = [2543+cat]
name_out = [2546+object_list.index(obj)]
context = [[33],[34],[35]]
```

Original broad category supervision is animal/instrument/other; the source maps
birds, fish, mammals and reptiles to animal but insects to other
(`ISC/data.py:122-134`). We did not silently substitute a new biological taxonomy.
The `.ex` input `i:` integers are not directly trusted by this loader: object
inputs are reconstructed from names and `leuven_size.csv` order; task IDs come
from the `C...` suffix (`ISC/data.py:138-144`). An apparent difference in raw
`.ex` object numbering is therefore not automatically an object-order bug.

Current target construction is:

```python
# NEW/training_adapter.py:59-64, 99-103
positive_pairs[:, task] = self.values[:, self.feature_tasks == task].any(axis=1)
self.pairs = np.argwhere(positive_pairs)
targets = self.values[pairs[:, 0], start:stop] * (
    self.feature_tasks[None, start:stop] == pairs[:, 1, None]
)
```

**Mechanism:** rare/full-inventory semantic distinctions, auxiliary identity
constraints, dense cross-task negatives, and the number of exposures per object
all change the learned hubs. An object with more represented tasks gets more
training rows. Identical BCE formulas do not make the effective objectives equal
when output inventories and object-task distributions differ. These are confirmed
design changes, not proof of a current implementation error.

### 4.2 Confirmed Original Loader Defect: Last Positive ID Dropped

```python
# ISC/data.py:142, load_leuven
out_pat = [int(x) for x in line.split('t:')[1].strip().split()[:-1]]
```

The actual first row ends `... 88 89 90;`. The final token is `90;`, not a
standalone semicolon. `[:-1]` removes feature 90 entirely. The historical adapter
retains this behavior only for literal replication
(`NEW/original_isc.py:97-103`); the corrected parser reads all IDs
(`NEW/training_adapter.py:12-17`).

The saved historical environment contains 1,532 all-zero semantic training rows
after dropping the only positive ID; corrected original targets contain none.
Existing tests record exact row and update parity:
`tests/test_original_isc_replication.py:15-40,43-76`. They were inspected, not rerun.

**Mechanism:** this changes which features must be separated and introduces
object/task pairs trained to suppress every output. Because feature ordering is
structured, the removed associations are not an independent random dropout
control. This can change hub sparsity, geometry and off-training-task behavior.
The bug is real and its correction was explicitly approved. **It is not yet
shown to cause nonmonotonicity:** historical/corrected 350-object controls have
Stage 1 results, not a clean full-coverage downstream behavioral comparison.
Do not restore the bug in production merely to imitate a cognitive effect.

### 4.3 Semantic Task Grouping Is Reconstructed, Not Original Label Recovery

Original semantic task is `int(out_context)-1`, already encoded in each `.ex`
row (`ISC/data.py:138-144`). Current mapping comes from frozen provisional
feature assignments (`NEW/provisional.py:194-209`).
`configs/task_taxonomy_32_reconstructed.json:2-10` explicitly states:

```json
"historical_numeric_correspondence": false,
"id_policy": "Zero-based Table A1 row order; NOT released ISC context IDs"
```

Numeric relabeling alone is not the concern: consistently permuted task IDs are
exchangeable under the architecture. **Different feature membership is.** New
assignments are unreviewed; omission of Associated object does not mean that
we know exactly which original associations were reassigned to which classes.
In the human retained inventory, tasks 3, 15 and 20 have no features or training
pairs (Synonym, Larger whole, Lexical expression), leaving 29 active tasks.

**Mechanism:** shared task cues change which object features must be jointly
retrieved or suppressed and thus the gradients into the semantic hub. Even
though Stage 1 task weights are not transferred, their training pressure on the
hubs is. A1 restoration is blocked pending independent, behavior-blinded labels;
the current comparison has not isolated this factor.

### 4.4 ISC Graph, Initialization and Biases

`ISC/models.py`, `ISCModel.__init__:129-165`,
`get_context_independent_rep:192-194`, `forward:225-233`, defines:

```text
h(o) = sigmoid(W_object onehot(o) + b_object)
t(k) = sigmoid(W_task onehot(k) + b_task)
d(o,k) = sigmoid(W_h h(o) + b_h + W_t t(k) + b_t)
feature_logits = W_direct h(o) + b_direct + W_dep d(o,k) + b_dep
```

Hidden widths are 64 hub, 16 task, 128 dependent. All six weight matrices start
uniformly in `[-.01,.01]`; with original default `biases=True`, all six biases
also use that range (`ISC/models.py:146-159`). Adam is created over all parameters.

Current graph/initialization is faithful for its selected bias mode:
`NEW/modeling.py`, `ISCModel:16-99`. A0 uses `biases=False` for five layers.
The direct output layer still has a trainable bias initialized to -2
(`NEW/modeling.py:54-72`), exactly as original no-hidden-bias mode
(`ISC/models.py:144,160-165`). It is **not completely bias-free** and this is not
an accidentally introduced fixed-bias implementation.

**Mechanism:** hidden biases alter sigmoid offsets, task gating and gradients;
direct output bias changes initial negative prevalence. But A3 restored the
original biased graph and initialization while retaining the new environment,
and yielded preference `.2125`, not recovery. Biases alone are not a sufficient
restoration in this setting. The result does not rule out interactions with the
original full inventory or taxonomy.

### 4.5 ISC Optimizer, Sampling, Loss and Stopping

Original `ISC/models.py:164-165,236-255`:

```python
self.loss_fn = nn.BCEWithLogitsLoss()
self.optimizer = optim.Adam(self.parameters(), lr=lr)  # default .05
batch_idxs = np.random.permutation(range(len(y)))
loss = self.loss_fn(output, y[batch_idx])
```

`load_isc_models:293-325` defaults to 30 epochs and batch 64 via `.train`.
`ISC/Simulations.ipynb`, cell 0, JSON lines 35-51, sets 30 epochs, ten models,
and `train_model=False`, ordinarily loading saved checkpoints. The explicit
training path is fixed-budget, not a maximum-error convergence procedure. A
state-dict checkpoint alone does not prove its precise historical fit invocation.

Current `NEW/train_isc.py`, `backward_bce:71-85`, `fit:180-190,226-257`, uses
the same dense mean BCE, uniform shuffled training rows, batch 64 and Adam, but
current saved configuration is `.01` with maximum absolute probability error
`<.1`, a 1,000-epoch/900-second cap. Human seeds converged at 93, 96, 93 and 92
epochs, or 4,929, 5,088, 4,929 and 4,876 updates. There is no negative sampling,
positive-class reweighting, or loss mask introduced by chunking:

```python
# NEW/train_isc.py:80-83
loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / (
    len(inputs[0]) * model.num_output
)
```

The local seeded `RandomState` replaces use of global NumPy RNG; it preserves
the sampling policy rather than promising the exact historical random sequence.
Device changes from original MPS-capable runs to current CPU can also change
rounding/optimization trajectories, but not the identified scoring algebra.

**Mechanism:** convergence on a narrow feature inventory can produce a different
semantic solution than fixed training on the original sparse, broad objective.
Perfect prediction on seen object-task pairs does not identify the original hubs
or guarantee the same context-sensitive generalization. Existing A4 reused
four `.05`/fixed30 human encoders: activation/cosine statistics became
original-like, but preference was `.3719`, not `.80`. Thus neither stopping/learning
rate bundle nor global activation statistics alone has recovered the effect.
A4 does not isolate learning rate from stopping or reproduce full original ISC.

### 4.6 Hub Extraction, Row Mapping, Normalization and Transfer

Original `ISC/models.py:192-194,275-279` extracts **sigmoid activations**, not raw
linear columns, context-dependent states or feature-output probabilities. Section
3's tensor provenance supports that exact transformation in the released table.
There is no evidence that a hidden L2 normalization was applied to the saved
table: it matches raw sigmoid model-0 rows numerically.

Current `NEW/extract_representations.py`, `extract:27-43`, computes the same
sigmoid with saved bias if present. `NEW/transfer_embeddings.py`,
`frozen_embedding:33-49`, appends an exact zero row without centering, scaling,
normalization or coordinate alignment. `EVAL/modeling.py`,
`initialize_model:79-96`, copies the table and freezes it:

```python
model.input_to_independent.weight.copy_(released_embedding)
model.input_to_independent.weight.requires_grad_(False)
```

Only these hubs transfer. All other downstream weights initialize fresh
(`NEW/transfer_embeddings.py:104-114`; `EVAL/modeling.py:21-27`). Stage 1's
16-unit task representation, 128-unit sigmoid-dependent representation and
feature heads do not become ISC-CI's learned ReLU context network or readout.

The old public launcher/freezing code is missing; equal saved tables across four
downstream seeds and successful fresh downstream reconstruction strongly support
using this fixed table as the reference. They are not direct proof of every
historical optimizer operation. The current pipeline explicitly verifies that
embedding weights do not change (`NEW/transfer_embeddings.py:170-175`).

**Mechanism:** there is no confirmed current extraction/normalization/padding-row
mismatch. The material differences are the learned table's content, activation
distribution, and original source-row reuse versus new object-specific training.
New versus released hidden coordinates are arbitrary; plugging one table into
another independently trained downstream network without aligning its weights
would not be a valid encoder-swap test.

### 4.7 Downstream Human Features and Episode Sampling Are Matched

Original `CI/data.py`, `gen_cico_dataloader:35-47`,
`CICODataset.__init__:72-86`, uses strictly `counts > n_rater_cutoff` then
`positive_object_count > n_obj_cutoff`. Released checkpoints specify both
cutoffs as 3, yielding 293 objects and 385 contexts. Current human matrix uses
the same strict `>3` twice (`EVAL/dataio.py`, `load_human_matrix:30-34`), not
`>=3` or a later LLM threshold. Existing registry validation compared every
row, column and binary cell against the released loader
(`NEW/human_registry.py:85-103`).

Original `CI/data.py`, `gen_sequence:104-127`, and current
`EVAL/dataio.py`, `CICODataset.__getitem__:117-140`, both:

1. Uniformly sample a feature context, then one or two supports.
2. Permute that context's positives and negatives separately.
3. Take supports from the positives and query all remaining objects.
4. Add a zero-feature dummy object to the matrix; it is a negative query.
5. Pad singleton support with the dummy index; add another dummy query for
   two-support episodes so batch shapes stay fixed.

The original expression `np.random.choice(range(len(self.ft_names)))`
(`CI/data.py:105`) refers to an attribute not defined by its checked-in
constructor. This is an actual runnable-release omission. Current code samples
`self.df.shape[1]` instead (`EVAL/dataio.py:118-120`). This restores uniform
feature sampling; it is not evidence for a different scientific distribution.
The saved original 3,200-update training logs show that some executable training
environment existed; the incomplete release cannot identify it fully.

**Mechanism:** human -> human differs at semantic pretraining, not at the supplied
second-stage matrix, task prevalence, or sampled support-count policy. Uniform
feature sampling is not uniform object sampling: feature prevalence determines
how often an object is available as a positive support. The fixed matrix holds
that policy constant but embeddings change the resulting contexts.

### 4.8 Downstream Architecture and the Count-Sensitive Mean

The relevant source is identical in original `CI/models.py`,
`get_context_rep:59-62`, and current `EVAL/modeling.py:32-35`:

```python
embedding = self.get_independent_rep(x)
average_embedding = embedding.mean(dim=1)
return self.nonlinearity(self.independent_to_context(average_embedding))
```

Both use a 64 -> 128 affine/ReLU inferred context, then sum a query projection
and a context projection before another ReLU and a bias-free scalar readout
(`CI/models.py:42-49,64-82`; `EVAL/modeling.py:21-27,37-50`). Biases in the
two integration projections still exist; only the final scalar layer lacks one.
There is no mask, valid-support denominator, normalized sum, or explicit count
feature. The zero embedding nevertheless supplies an implicit count signal.

Let `h(a)=mu+r(a)` and `h(b)=mu+r(b)`, with each model's own mean `mu`:

```text
x_single = (h(a) + 0)/2      = mu/2 + r(a)/2
x_pair   = (h(a) + h(b))/2   = mu + (r(a)+r(b))/2
x_single - x_pair           = -mu/2 - r(b)/2
```

Thus count and content are entangled **before the first context ReLU**. Within
an unchanged gate region, if `A` is the context affine map, `B` the
context-to-dependent map, `w` the readout, and `D_c,D_d` their ReLU gate diagonals,
the local directional sensitivity includes:

```text
d score / d support_mean = w^T D_d B D_c A
```

The removed embedding can project either positively or negatively through this
learned path. Positive hub coordinates do not force either preference. Gate
changes also depend on the fixed query projection. This explains how responsive
context can have the wrong task-specific direction without a broken averaging
implementation. It also explains why a shared logit offset/rescaling cannot
repair the native rankings, while a support-count-specific input shift can.

### 4.9 Downstream Loss: Padded Slots Are Supervised, Not Masked

Original `CI/models.py`, `fit:128-152`, specifically `142-149`:

```python
support_ft_loss = F.binary_cross_entropy_with_logits(support_ft_pred, support_y)
query_ft_loss = F.binary_cross_entropy_with_logits(query_ft_pred, query_y)
ft_loss = support_ft_loss + query_ft_loss
loss = self.task_loss_wt * task_loss + (1-self.task_loss_wt) * ft_loss
```

Current `EVAL/modeling.py`, `losses:67-76`, and `EVAL/training.py`,
`train_model:49-54`, preserve these separate block means and the `.5` task-loss
weight. **The support BCE is not averaged together with all query cells.**

For 293 objects, both episode types have two support slots and 293 query slots:

| Episode | Support targets | Dummy negative appearances | Positive query targets for a feature with k positives |
| --- | --- | --- | --- |
| One support | `[1,0]` | Once in support, once in query | k-1 |
| Two supports | `[1,1]` | Twice in query | k-2 |

Each support cell has coefficient `.5/2 = .25` in the final feature-loss terms;
each query cell has coefficient `.5/293`. A dummy negative in the singleton
support therefore has about **146.5 times** the coefficient of one query cell.
The task-label CE adds another `.5` term; support and query BCE do not exhaust
the objective. These are algebraic coefficients, not measured gradient norms.

**Mechanism:** the model must classify the dummy as negative while endorsing
the real support under singleton contexts, but endorse two real supports under
pair contexts. The context must also identify the feature label. This makes
embedding offsets and gate placement consequential; the training problem is
not invariant to support-size normalization. It does not mathematically force
the observed sign on real held-out queries, and is shared rather than a new bug.

Do not substitute `CI/models.py:97-106`, `train_on_batch`: that helper instead
size-weights the BCE blocks and returns losses without the `fit` update loop.
It is a different defined objective, not the source matched by current training.
The separate `train_on_batch_matrix:109-121` is another path, not evidence that
the released 1-and-2-shot checkpoints were trained with the matrix objective.

### 4.10 Actual Downstream Schedule, Metadata and Initialization

Current settings are fixed at 400 epochs, 1,024 fresh episodes/epoch, batch 128,
Adam `.001`, task-loss weight `.5`, and support sizes `[1,2]`
(`NEW/transfer_embeddings.py:22-30`; `EVAL/training.py:27-54`). This gives 3,200
updates. There is no downstream convergence-based stopping, fine-tuning of hubs,
behavior-based early stopping, or transferred Stage 1 optimizer.

This audit read all four released checkpoint dictionaries:

- Saved `epoch=400`; `metrics` contains 3,200 rows, epochs 0-399 and final
  `batch_idx=7`, consistent with eight batches of 128 per 1,024-episode epoch.
  First logged task accuracies also have 1/128 resolution.
- Saved model parameters specify `.001`, `.5`, ReLU, `input_d=294`, hub 64,
  context/dependent 128, and feature-context head 385.
- Saved `dataset_params` also contains contradictory
  `n_train_epochs=100` and `batch_size=1024`. These are stale/inconsistent with
  the actual per-batch logs; do not change our schedule to match them literally.

The exact original launcher and optimizer state are absent. Consequently one
cannot certify every historical RNG draw or optimizer attachment from this
release. Current fresh-network initialization and shared-original-table baseline
reproduce the effect statistically, which substantially lowers this explanation's
priority. It is stronger evidence than assuming all constructor defaults or all
metadata fields describe the run.

## 5. Nonmonotonicity Stimulus and Scoring Audit

Authoritative observations:
`CI/data/generalization_experiments/context_dependent_nonmonotonicity.csv`.
Static inspection found 979 observations, 29 participant IDs and 80 unique
stimulus pairs. In all 80:

- Both arguments have the same primary premise and conclusion.
- Argument 1 contains one added second premise.
- Argument 2's second premise is missing.

Names in the original observation file are plurals, for example
`Airplanes, Rhinos -> Crows` versus `Airplanes -> Crows`.
Current `EVAL/behavior.py`, `load_tasks:45-73`, uses the original singular/plural
dictionary, not a new fuzzy semantic matching rule. Item grouping retains missing
premises with `dropna=False` (`item_table:94-109`). Dropping those rows by a default
NaN-excluding groupby would be a bug, but that is not the current implementation.

Original `CI/analysis.py`, `calc_argument_strength:32-73`, explicitly pads the
single premise with object index `len(dataset.df)`, calculates inferred context,
then returns the conclusion's **raw** feature logit. There is no subtraction of
premise scores, no evaluation of the added premise as the conclusion, and no
LCA call. `normalize=True` optionally applies sigmoid at `103-104`; a common
monotone sigmoid cannot change strict within-item ordering.

Current `EVAL/simulations.py`, `score_arguments:19-70`,
`_paired_arguments:159-172`, and `EVAL/behavior.py`, `predict_task:161-166`, preserve:

```python
prediction = argument2_logit - argument1_logit
model_choice = prediction > 0
```

Ties are False, not a fitted probability or 50% endorsement. Native preference
is the fraction of unique pairs with positive margin, not accuracy, mean sigmoid
rating, or a participant-weighted fraction. Human participant median and mean
item endorsement are different summaries and should not be interchanged.

### 5.1 What the Original Notebook Does and Does Not Verify

`CI/1. Part 1 Inductive Inference.ipynb`, cell 1, JSON line 45, loads downstream
seed 3. Cell 12, lines 7326-7344, plots human/LLM responses under the label
"Agreement with ISC-CI." Cell 15, lines 8726-8749, builds the paired arguments
and uses strict `argument2 > argument1` for GPT-3.5's unpaired ratings; it does
**not** calculate ISC-CI's 80 item margins there. Its empty-string second premise
is used for an LLM merge, not passed as a valid object to the ISC-CI scorer.

Therefore `.796875` is our saved four-released-seed native scorer result, not a
literal four-seed statistic computed in that notebook cell. The 33-check fidelity
gate tests the available released notebook statistics/scorer and statistical
original-embedding reconstruction. It is not a claim that the independently
retrained 385-feature semantic encoder reproduces original ISC pretraining.
The original stimulus-generation/selection procedure for these 80 human items
is not supplied; the notebook's label alone cannot prove model-based selection.
Possible original-model-specific stimulus selection remains an external-validity
caveat, not an established implementation explanation.

## 6. Existing Results That Constrain Explanations

All numbers below were read from completed reports/tables; no predictions were
regenerated for this audit. Four downstream seeds and 80 original items unless
otherwise stated.

| Condition | Native argument-2 preference | Mean raw margin |
| --- | ---: | ---: |
| Released reference | .796875 | +1.0209 |
| Fresh downstream, released original hub table | .787500 | +1.1231 |
| New human hubs -> human contexts | .296875 | -1.0531 |
| V2 hubs -> human contexts | .378125 | -.5565 |
| Calibrated fixed-B V4 hubs -> human contexts | .359375 | -.8354 |
| Random-feature hubs -> human contexts | .475000 | -.0910 |

Sources: `DIAG/trace/per_seed_summary.csv`,
[completed diagnostic report](../../ISC-CI_LLM_validation/reports/semantic_retraining_encoder_diagnostics_20261103/RESULTS.md),
and `STUDY/original_baseline/fidelity_gate.json` (33 required checks, passed).
The reconstructed original condition reuses the **released semantic table**:
it is not an independently trained original full-inventory semantic encoder.

### 6.1 Context Is Active; Common Scale and Endpoint Decompositions Are Not Causes

Saved mean context-change norms are 11.35 released versus 11.59 new human;
dependent-change norms are 9.06 versus 8.73. Swapping inferred contexts reverses
all same-query margins; holding context constant ties them. These interventions
establish an active path, not correct semantic direction. Equal-query swaps also
have an algebraic sign-reversal identity, so their success is not independent
proof of human-like contextual reasoning.

Every native disagreement is already present before deterministic ranking.
The actual LCA task is separately the 41-set contextual-similarity experiment,
not this nonmonotonicity task. Fixed-gate decompositions at both endpoints have
different signs; they cannot identify a unique "percent caused by gating"
(`NEW/encoder_diagnostics.py:133-174`).

### 6.2 Generic Count Bias and Task-Specific Departure Both Differ

The saved independent count probe uses 1,317 frozen supports and all 293 queries,
excluding queries that are in support; human judgments and the 80 item outcomes
do not fit its offset (`NEW/encoder_count_probe.py:27-52,67-77`).

| Model | Generic singleton-minus-pair offset | Original-item mean margin | Count-centered diagnostic preference |
| --- | ---: | ---: | ---: |
| Released | -.6618 | +1.0209 | .91875 |
| Reconstructed original | -.5995 | +1.1231 | .915625 |
| New human | -1.3760 | -1.0531 | .58125 |
| A4 fixed30 human | -1.3619 | -.6673 | .70000 |

Source: report `source_data/support_count_diagnostic_means.csv`, lines 6-10.
The mean task-specific departure, defined descriptively as item mean minus
generic offset, is approximately +1.683 for released and +.323 for new human.
This is not an exact matched-item causal baseline or a decomposition of preference
percentages: the probe and human-trial support distributions differ. Nevertheless,
the still-large centered gap rules out the claim that subtracting one generic
support-count intercept completely explains or repairs the original difference.
Centered results remain non-native diagnostics, not improved benchmark scores.

### 6.3 Activation Statistics and Targeted Restorations

Saved released versus new-human hub statistics:

| Statistic | Released saved 293 table | New human, mean across seeds |
| --- | ---: | ---: |
| Activation mean | .3272 | .5074 |
| Activation variance | .1400 | .1062 |
| Mean pairwise cosine | .4318 | .7103 |

These demonstrate different offsets/relative geometry, not that information has
vanished. The current representation is not simply "more saturated": the saved
fraction of entries below .01 or above .99 is actually much smaller for new
human hubs. Mean activation is not the same as sigmoid saturation. Low cosine
or matching the original mean alone is not sufficient for the original behavior.

| Restoration/control | Native preference | What has actually been tested |
| --- | ---: | --- |
| A3 original biases | .2125 | Biases/initialization alone in the narrow new environment |
| A2 verified auxiliary | .3000 | Size/category/naming on 266 verified objects, not full original training |
| A2 shuffled size/category | .3031 | Same auxiliary capacity/exposure, naming retained |
| A0 semantic-exposure control | .2781 | Semantic repetition matched to A2's training epoch count |
| A4 existing fixed30 | .3719 | .05/fixed30 optimization bundle; zero new semantic fits |

A2 has 35 tasks/683 outputs and only 798 auxiliary patterns; original ISC has
36 tasks/2,896 outputs and 1,050 auxiliary patterns. Current verified-only targets
are explicit in `NEW/encoder_ablation.py:65-125,129-155`. New dense output slots
also change loss dilution/cross-task negatives. The shuffled control preserves
naming; it tests size/category alignment beyond naming, not all auxiliary
information. A0's exposure control does not match auxiliary gradients or capacity.

A3-A0 and A2-A0 paired preference intervals include zero; both restorations remain
well below the released reference. This is failure to restore, not formal
equivalence or proof the original components never matter. A4's activation/cosine
statistics are original-like but its hubs remain nonconverged. Source-equivalence
checks and confounds are recorded at `NEW/encoder_schedule_probe.py:43-100`.
Full taxonomy restoration remains blocked, and no factorial combinations were run.

## 7. Ranked Explanations

| Rank | Explanation | Evidence and status |
| --- | --- | --- |
| 1 | Different task-relevant hub structure interacting with the same count-sensitive ISC-CI learning problem | Strongest supported family, not a uniquely identified historical cause. Same downstream pipeline restores .7875 with released hubs but gives .2969 with newly learned hubs. Broad original pretraining, grouping and targets remain different. Both count bias and task-specific departures differ. |
| 2 | Shared zero-padding plus separate support/query losses turns embedding offsets into a count/content interaction | Confirmed computational route; stronger generic bias observed. Not an original-versus-current code discrepancy. A4 and count-centering show simple global activation or additive count bias alone is insufficient. Direct input-level mean/count intervention remains untested. |
| 3 | Narrow feature inventory plus changed semantic task membership and corrected suppression targets | Confirmed objective differences with a credible hub-learning mechanism. Only 29 current tasks active; 1,532 historical zero-target rows; no isolated full-inventory/taxonomy/parser downstream test. Cannot rank these components individually from existing data. |
| 4 | Original source-row reuse and object translation/identity substitutions | Newly confirmed tensor-level discrepancy. Some mappings plausible, others questionable. Gap persists on 75 verified-role items, weakening a purely test-item mapping explanation; downstream training effects remain unresolved. |
| 5 | Optimization solution/initialization or interactions among original components | Schedule bundle tested once (A4) without recovery; biases alone tested without recovery. Combinations, precise optimization factors and original semantic-seed variability remain unresolved. CPU/MPS/RNG drift is lower priority than the large objective differences. |
| 6 | Missing auxiliary supervision or biases alone | Negative restoration evidence from A2/A3, not enough to rule out full-inventory interactions, full metadata, or loss/capacity differences. |
| Low / contradicted | New LCA mapping; missing context use; missing sigmoid; newly normalized hubs; padding/averaging mismatch; wrong second-stage human matrix | No supporting current-path discrepancy; scorer parity, zero-row checks, matched episodes and recovered original-table baseline argue against these. |
| Unknown provenance | Original stimulus/model selection or missing original training launcher | Real limits of the release, not demonstrated causes. Do not claim original-model-specific stimulus selection without its construction code/data. |

The word "bug" is warranted for the last-ID parser and missing `ft_names`
attribute, not automatically for an intentional new training environment or
the shared padding/loss convention. Another original defect, reversed arguments
in `ISC/models.py:21-22`, `BCEMetric.__call__`, affects its logged diagnostic BCE,
not the actual `BCEWithLogitsLoss` backpropagation at `247-250`; it is not an
explanation for this preference reversal. Current dense BCE and graph equivalence
should not be confused with exact equality of training data or checkpoints.

## 8. Smallest Decisive Next Test: Mean-Neutral Padding, Context Path Only

**Recommendation only. Not implemented or executed in this audit.**

The highest-value no-retraining test is a within-checkpoint intervention that
separates the common hub-mean increment from the added object's residual content.
It addresses rank 2, the specific proximal mechanism, without pretending to
identify whether full inventory, grouping or target correction caused rank 1.
The original-table reconstruction has already supplied the broad encoder-level
control, so simply training another original-table downstream seed adds little.

For each released/new-human checkpoint, let `mu` be the mean of its 293 real
embeddings (exclude padding). For the same frozen arguments, compare:

```text
Native:             x_single = (h(a) + 0)/2
Mean-neutral count: x_single* = (h(a) + mu)/2
Unchanged pair:     x_pair = (h(a) + h(b))/2

x_single* - x_pair = -(h(b)-mu)/2
```

Only the average input to `independent_to_context` changes for singleton
supports. Keep the zero embedding stored in the model, query embeddings, all
weights, pair context, argument identity and scoring unchanged. This is not
changing all model embeddings or swapping differently initialized coordinates.
It can reuse saved query projections/argument traces plus checkpoint weights;
no training, LCA, human mapping fit or new labels are needed.

Use all four existing released and new-human checkpoints and all 80 original
items, with the same frozen probe supports as a nonhuman control. Record the raw
margin, choice sign, context/dependent gate changes, and seed/item uncertainty.
Use each model's own `mu`; no cross-network coordinate comparison. Do not choose
an offset, direction, seed or subset by human response performance.

The margin admits a transparent conditional-path decomposition:

```text
native_margin = score(x_single) - score(x_pair)
residual_margin = score(x_single*) - score(x_pair)
mean_shift_component = score(x_single) - score(x_single*)
native_margin = residual_margin + mean_shift_component
```

This is exact along the specified path, not a unique causal percentage in a
nonlinear network. It intervenes before both ReLUs; unlike subtracting a global
output intercept, it can reveal a count-induced gate change. Nonzero padding is
out of the trained support convention: label the result as an OOD mechanistic
counterfactual, never as native recovered human performance or a production fix.

Decision rules:

- A large selective reduction of the new-human directional deficit supports a
  substantive mean/count-input contribution, beyond the previous output-offset
  diagnostic. It still does not establish the cause of the original mean.
- Little change, or similar residual deficits in released and new conditions,
  argues against the simple mean-shift account as the main proximal explanation.
- A remaining released/new gap implicates item-specific structure and its
  learned integration; it does not distinguish feature inventory from taxonomy,
  corrected targets, mapping reuse or training interactions.

No no-retraining test can uniquely identify the **historical training cause**
among those bundled changes. That would ultimately require a separately approved
controlled training comparison with verified original labels/mappings. It should
not be inferred from a null restoration, an RDM correlation, a mismatched
embedding-table swap, or a newly tuned behavioral score.

## 9. Audit Reproduction and Preservation

The new provenance inspection is reproducible without models or behavioral calls:

1. Read saved `item_input_to_hub_weights.weight` and `.bias` from each
   `ISC/models/csc_model_{0..9}.torch` state dictionary.
2. Compute the 350 one-hot hub columns' sigmoid values as in section 3.
3. Read the four ISC-CI saved embedding tensors; verify identity and zero padding.
4. For each real released row, compute maximum absolute coordinate error to each
   model-0 row. At `1e-6`, require exactly one match per row; count distinct matches.
5. Independently verify that the 266 approved crosswalk indices agree with these
   numerical source indices. Numerical provenance does not approve new metadata.
6. Read checkpoint metadata/log lengths and existing CSV/report statistics;
   do not invoke `fit`, a model forward method, `run_predictions`, or a simulation.

Static snippets were executed directly, not installed as new scientific code.
Only this document and the existing scratchpad are changed by this audit.
The protected-source/manifest snapshot covers 460 files; its sorted path/content
digest is `636d85f573631738b62b16ec7d46a74fdc5e0e111fbf870c5e5d037ca79bc493`.
No new regression tests were run, because existing tests include training and
simulation calls; their prior results are evidence from the completed work,
not newly executed audit experiments.

**Bottom line:** the release's approximately .80 is supported by one specific
full-environment semantic solution and fresh downstream context learning. Our
approximately .30 is produced by a substantially different learned semantic
solution under the same downstream count-sensitive machinery. Existing evidence
localizes the failure to context-conditioned argument integration/readout and
shows both a stronger generic singleton penalty and a weaker contextual departure
from it. It does not yet establish one original programming error, one missing
class, or one absent auxiliary task as the cause.
