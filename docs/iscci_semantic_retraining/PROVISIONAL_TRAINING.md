# Provisional ISC Training and Original Replication

## Investigator Decision

On 2026-11-03 the investigator explicitly requested training before human
feature-task verification, plus retraining the original ISC through our pipeline.
This is an **additional unreviewed exploratory arm**, not a waiver of the
confirmed experiment's review gates. No reviewer approvals were invented, no
ambiguous assignment was silently resolved, and no source matrix was changed.
The current Qwen IDs, including the three uncertain compound descriptions, are
snapshotted by archive hash. Corrected annotations require new training.

## Reference Definitions

| Arm | Objects | Tasks | Outputs | Biases | Targets |
| --- | ---: | ---: | ---: | --- | --- |
| Historical executable reference | 350 | 36 | 2896 | Released default, trainable | Literal released parser; auxiliary size/category/naming included |
| Corrected original-environment control | 350 | 36 | 2896 | Same default | Only attached-semicolon parsing corrected |
| New human/LLM/random feature models | 293 | 32 | Source dependent | Approved no-hidden-bias graph | Corrected matrix-native full targets; no auxiliary tasks |

The historical reference deliberately retains 1,532 zero-target rows caused by
the released parsing bug. It is not a policy reversal for new models. The
original 6,007 semantic plus 1,050 auxiliary patterns total 7,057; tests compare
every reconstructed row with the **unedited** original loader. Same-seed,
same-batch training updates match upstream in both bias modes. Original numeric
task IDs suffice for this reference; no missing named-class dictionary is invented.

## Training Sequence

1. Fixed-budget diagnostic: four seeds for each of 12 enabled matrices, plus
   four seeds each for historical/corrected original controls: **56 models**.
   Original notebook settings: 30 epochs, batch 64, Adam 0.05. All finished, but
   none reached maximum absolute error <0.1; several small inventories underfit.
2. Training-only human pilot: the pre-existing PRD pilot rate 0.01, batch 64,
   convergence threshold 0.1, cap 1,000 epochs / 900 seconds. Human seed 0
   converged at epoch 93, maximum error 0.09823, positive recall 1.0.
3. Matched convergence arm: four seeds for each enabled matrix, the same rate,
   criterion and caps across all sources: **48/48 converged**. These outputs are
   separate from the fixed-budget diagnostic. No behavioral outcomes chose the
   settings; human/LLM task labels were not altered.
4. A separately labeled posthoc original-reference extension adds historical
   seeds 4..9, matching the notebook's ten-model ensemble. All seeds 0..9 are
   retained without selection. Training settings and tolerance are unchanged.

The two large completed V4 ensembles remain deferred. Enabled sources are human,
random_human, V2, V3 A/B/C, V3.1 A/B/C, fixed-B V4 locked/calibrated, and V4
ensemble source-only. Four model seeds reuse one fixed random feature matrix.

## Original Results

The original notebook's **Analysis 2** is executed using the original feature
representations, filtering, cosine/correlation definitions and bootstrap code,
with 10,000 draws. No sampling fixes were substituted, including the original
padded-index sampling behavior. A fixed bootstrap seed and one Numba thread make
this re-execution reproducible within the recorded runtime.

| Ensemble | Context-Independent r | Context-Dependent r |
| --- | ---: | ---: |
| Reported notebook, rounded | 0.38 | 0.52 |
| Released ten checkpoints | 0.376614 | 0.524012 |
| Retrained four | 0.339654 | 0.473232 |
| Retrained ten, posthoc size match | 0.367799 | 0.507822 |

The initial four-seed control **fails** the prespecified +/-0.05 tolerance for
one metric. That result remains in the original report. The matched ten-seed
diagnostic passes the unchanged tolerance. It is not a formal equivalence test
or a claim of exact weights, strict convergence, or all-paper behavioral
replication. This is evidence for training/mechanistic and core-RSA fidelity,
not validation of Qwen's feature-task annotations. The original empirical
directional p=0 means zero events in 10,000 samples, not a literal probability zero.

## Comparisons and Limits

Per-seed results, across-seed means/intervals, learned hub RDMs and original
self-agreement tables are saved. Hub comparisons average RDMs, not independently
seeded hidden-unit coordinates. Input dimensions and auxiliary supervision differ
between the original environment and the matched new experiments.

Object matching uses case, whitespace and underscores plus category consistency.
There are **266/293** unambiguous common objects. Three apparent exact-name matches
(bowl, axe, rope) conflict in category and are excluded from the comparison only;
24 names remain unmatched. No semantic aliases were guessed and no object was
removed from training. Crosswalk and pairwise RDM vectors are saved.

Convergence establishes that task targets were learned, **not** that labels or
human behavior are correct. No downstream ISC-CI model was trained in this arm,
and no human behavioral dataset was used for schedule selection. Human annotation
review remains pending. Do not use these results to change labels toward better
behavioral fit. Standard reviewed training/checkpoint gates remain separate;
provisional checkpoints are rejected by the ordinary reviewed loader unless an
explicit protocol is requested.

## Reproduction

Use the scientific environment with pandas 2.3.2. The original analysis additionally
needs compatible Numba/llvmlite. Locally Numba's installed llvmlite was incompatible;
llvmlite 0.45.1 was installed **only** in `/private/tmp/iscci-original-rsa-deps`,
selected with PYTHONPATH for analysis. The scientific environment was not modified.
Fixtures and training do not require importing Numba.

The original 345-file frozen bundle is unchanged. A separate deterministic
14-file original-ISC supplement includes missing metadata, feature representations,
analysis/notebook and the ten released checkpoints. Standard input install/check
now also verifies/restores this supplement, bringing the default set to 359 files.
Both installers refuse to replace different existing scientific files.

```bash
git lfs pull --include='ISC-CI_LLM_validation/inputs/*.tar.gz' --exclude=''
python ISC-CI_LLM_validation/run_semantic_inputs.py --install

# Each stage is resumable. --allow-unreviewed is intentionally mandatory.
python ISC-CI_LLM_validation/run_provisional_isc_training.py --stage all --allow-unreviewed --workers 4
python ISC-CI_LLM_validation/run_provisional_isc_training.py --stage reference10 --allow-unreviewed --workers 4
python ISC-CI_LLM_validation/run_provisional_isc_training.py --config ISC-CI_LLM_validation/configs/provisional_isc_convergence_pilot.json --stage all --allow-unreviewed --workers 1
python ISC-CI_LLM_validation/run_provisional_isc_training.py --config ISC-CI_LLM_validation/configs/provisional_isc_convergence.json --stage all --allow-unreviewed --workers 4
```

The convergence config pins the already completed local reference-RSA cache hashes.
For a fully fresh reference run on another runtime, preserve the new reference
report separately and pin its hashes in a new convergence config/output namespace
before training; do not overwrite previous scientific results. Comparison caches
are not pretrained initialization weights. All semantic models initialize from
scratch. Preparing a changed archive/config/mapping in an existing namespace fails.

Model roots under validation artifacts:
`semantic_retraining_20261103_provisional_fixed30`,
`semantic_retraining_20261103_provisional_convergence_pilot`, and
`semantic_retraining_20261103_provisional_convergence`.
Reports have corresponding names under validation reports. The original matched
ten-seed report is `ORIGINAL_REFERENCE10.md` under the fixed30 report root.
