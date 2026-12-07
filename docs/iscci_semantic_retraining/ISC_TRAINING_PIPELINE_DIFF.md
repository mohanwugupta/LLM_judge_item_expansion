# ISC Training Pipeline Diff

Historical audit below; implementation has since changed. Native ISC is now the
default. See `ISC_DISCREPANCY_LEDGER.md` and
`ISC_PRACTICAL_REPLICATION_RESULTS.md` for current repairs, results and scoped
readiness. The earlier source-only findings are retained for provenance.

Date: 2026-11-22. Investigator clarified the scope: **ISC only, not ISC-CI**.
Source, saved-data and gradient investigation; no new fitted models, labels,
thresholds, or behavioral experiments. Paths below are relative to
`ISC-CI_LLM_validation/`.

## Conclusion

The older current-data ISC run changed the training problem substantially. The
latest native reference instead executes the original ISC constructor/train
method and reproduces core ISC RSA within the frozen tolerance. A separate
downstream ISC-CI result is not evidence that this ISC reference failed.

Extra infrastructure makes the project harder to understand, but there is no
observed gradient discrepancy attributable to it. **Do not discard the project.**
Use the pinned original ISC engine plus a small current-data adapter; keep hashes,
saved results and reporting outside the scientific engine. The current entry
point still defaults to legacy training, and new-data original-first ISC is
coupled to downstream gates. Those are workflow issues worth separating.
No scientific refactor or gate change was performed during this investigation.

## Original Versus Our ISC Paths

| Component | Original ISC | Older current-data human ISC | Latest native reference |
| --- | --- | --- | --- |
| Objects | 350 | 293 | 350 |
| Semantic outputs | 2,541 | 385 | 2,541 |
| Auxiliary outputs | 2 size +3 category +350 naming | None | Same355 as original |
| Tasks | Original33 semantic +3 auxiliary | Qwen32;29 active on retained human features | Original36 numeric IDs |
| Hidden widths | Hub64, task16, dependent128 | Same | Same |
| Hidden biases | Enabled | Disabled; direct output bias remains trainable | Enabled |
| Initial weights | Uniform [-.01,.01] | Same weight range, different bias mode | Native initialization |
| Optimizer | Adam .05 | Adam .01 | Native Adam .05 |
| Batch size | 64 | 64 | 64 |
| Stopping | Fixed30epochs | Maximum error <.1; caps1,000epochs/900s | Fixed30epochs |
| Targets | Literal original loader | Approved complete targets | Literal original loader |
| Rows/epoch | 7,057 | 3,372 | 7,057 |
| RNG/backend | Global streams; original storage MPS | Explicit seeds, CPU | Explicit independent seeds, CPU |

Sources: upstream `IntegratedSemanticsControl/models.py:129-166,236-255,293-325`;
upstream `data.py:113-175,248-261`; `semantic_retraining/provisional.py:182-208`;
`configs/provisional_isc_convergence.json`; `semantic_retraining/train_isc.py:17-27`;
`semantic_retraining/upstream_faithful.py:60-67,322-405`.

The original reference needs no Qwen classifications: its numeric task IDs are
already in the original `.ex` rows. Qwen labels construct the new-data examples.
The293-object/385-feature human model is an **adapted human ISC**, not the
original350-object human reference. Preserve both as distinct conditions.

## Confirmed Differences and Mechanisms

### Inventory and auxiliary supervision

Original `data.py:164-169` adds size/category/identity targets for every object.
The older adaptation uses `TaskDataset(matrix, mapping["assignments"], 32)`
at `provisional.py:208`, without those additional outputs or examples.

`training_adapter.py:59-64` creates one example for each positive object-task
combination. Inventory/task coverage therefore changes exposure per object,
not just output dimensionality. Omitting auxiliaries removes direct pressure
to encode size, broad category and identity in the hub. These are objective/data
changes, not evidence of an infrastructure bug.

### Feature-task memberships

Original `data.py:138-144` obtains tasks from each row's `C...` suffix. Current
`training_adapter.py:54-64,99-103` uses frozen Qwen feature assignments.
Consistent numeric relabeling is exchangeable; changing which features share
a task is not. It changes task-conditioned retrieval/suppression gradients.
The approved32-class reconstruction is not recovery of original33 memberships.
Do not relabel the original human reference with Qwen to obscure this difference.

### Biases, optimization and stopping

Original `models.py:139-165` enables biases and initializes them uniformly.
Current `modeling.py:25,67-72` defaults to no hidden biases, leaving the direct
output bias trainable and initially -2. `TrainingConfig` also defaults to
`biases=False` (`train_isc.py:27`). The older convergence config selects .01
instead of original .05. Completed adapted human fits took roughly92-96epochs.
The original fits stop after30passes, not after satisfying a maximum-error gate.
Matching widths alone does not match this optimization procedure. The latest
native reference restores the original choices together.

### Actual upstream target-parser defect

Original `data.py:142`:

```python
out_pat = [int(x) for x in line.split('t:')[1].strip().split()[:-1]]
```

Because the semicolon is attached to the last ID, this drops a positive feature,
leaving1,532 zero-target semantic rows. The literal reference retains them;
new-data training uses the investigator-approved full targets. This is a real
upstream error but an explicitly authorized correction, not a hidden new bug.
Released checkpoint0 fits literal targets better than corrected targets
(BCE about .000076 versus .003044), supporting this historical interpretation.
Do not silently restore this defect in current-data training.

### Unrecoverable historical RNG/backend provenance

Original `models.py:311-315` trains models sequentially without reseeding each
one. Native jobs explicitly seed Torch/NumPy for independent fits
(`upstream_faithful.py:365-370`). Original `utils.py:4-10` selects MPS when
available; released ISCcheckpoint0 has MPS storage tags. Our native fits use CPU.
Storage tags establish serialization provenance, not the entire training history.
Original state dictionaries contain no initial weights, optimizer state, RNG
states, epoch history or dependency manifest. File index0 is not historical
RNG seed0. Exact learned weights cannot be promised from the available recipe.
These differences are unresolved, not demonstrated causes of failed ISC results.

### Default routing and scope coupling

`run_semantic_retraining.py:9-26` defaults `--profile` to `legacy`; native
original-first dispatch requires an explicit flag. Documentation recommending
the flag does not change that default. Additionally,
`upstream_faithful.py:718-750` requires downstream replication before new-data
ISC fitting. That is not a clean dependency for this ISC-only objective.

A future ISC-only refactor should expose one unambiguous entry point and an
ISC-specific replication criterion, preserving historical commands/results.
Do not silently relax or rewrite any existing frozen scientific gate.

## Does Our Infrastructure Change ISC Math?

Checks executed on the actual original350-object inventory, not just a toy:

- All7,057 object/task input rows and all2,896 target columns matched the
  historical adapter bit-for-bit, including empty-target rows.
- All native and adapter parameters matched at the same initialization.
- On the first64 original training rows, every parameter gradient matched
  bit-for-bit under dense BCEWithLogitsLoss. No optimizer step was taken.
- The completed native fits themselves invoke original `.train`, not the custom
  chunked loop: ten runs,30epochs/3,330updates each.
- Existing tests additionally compare actual small-fixture optimization updates.
  This does not establish identity of an unknown historical30-epoch trajectory.

Evidence: `artifacts/upstream_pipeline_diff_20261122/computational_parity.json`.
That record also contains downstream checks made before the scope reminder;
those are not used to judge ISC success. All79 audited checkpoint hashes were
unchanged. No new model was fitted during the audit.

Custom `train_isc.py:71-84` uses summed BCE divided by batch size times total
outputs, not positive weighting or negative sampling. Output chunking can change
floating-point summation, especially across devices. Direct native training is
easier to inspect, but these checks do not identify a chunking/math error.

## Actual ISC Replication Status

| Original Analysis2 statistic | Released ten | Fresh native ten |
| --- | ---: | ---: |
| Context-independent RSA | .376618 | .367443 |
| Context-dependent RSA | .523999 | .507949 |

Both differences are below the frozen absolute .05 tolerance. This is closeness
under the specified criterion, not a formal equivalence test or proof of every
original ISC result. Original10,000-draw analysis/filtering/sampling is retained.

An additional static saved-hub comparison used within-model cosine RDMs, not
individual-unit alignment. Fresh encoder0 versus released encoder0 has Spearman
.750611 on the mapped293-object subset. Released encoder0 versus the other nine
released encoders ranges .670318-.733921. Fresh0 is not obviously an outlier in
this geometry check. No behavioral predictions were generated. Full pairwise
data: `artifacts/upstream_pipeline_diff_20261122/semantic_rdm_cross_seed_agreement.csv`.

Original `Simulations.ipynb` also includes conceptual-structure evaluations,
size substructure/orthogonality, task-control representations, blocked/interleaved
learning, and behavioral size-task performance. Some branches train additional
comparison/control/task-learning models. Core Analysis2 success does **not**
verify all those experiments. This remaining ISC verification work should be
tracked separately from any ISC-CI phenomenon.

## Recommended Small ISC Boundary

```text
Original reference:
  original data.make_training_data
    -> original models.ISCModel
    -> original model.train(epochs=30, batch_size=64)
    -> original ISC representations/simulations

Current human / LLM adaptation:
  frozen matrix + feature-task labels + explicit auxiliary metadata
    -> small object/task/target adapter
    -> same original ISC constructor and train method
    -> ISC-only training/representation evaluation
```

Use original enabled biases, initialization, Adam.05, batch64, fixed30 and dense
BCE unless a separately declared training-only study changes them. Disclose
inventory, row-count,32/33-task, corrected-target and metadata-coverage differences.
Existing266 verified metadata mappings do not authorize invented labels for the
other27objects. Equal epochs across differing datasets do not mean equal updates
or equal semantic/auxiliary exposure.

Keep provenance/resume/reports outside the scientific engine. Do not automatically
run ISC-CI or use its behavioral outcomes to select ISC settings. First inventory
which original ISC simulations have been verified, then extend source-faithful
verification without claiming already completed results. No further fits or
simulations were automatically started here.

Pinned original source: `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`.
[Public original ISC repository](https://github.com/tylergiallanza/IntegratedSemanticsControl).
The public page was checked; pinned local files define these line references.
Existing scientific sources, configs, labels and result artifacts were unchanged.
