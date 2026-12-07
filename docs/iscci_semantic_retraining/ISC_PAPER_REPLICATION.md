# Original ISC Experiment Replication

## Correction From the Isolated Audit

The later `ISC_CLEANROOM_AUDIT.md` supersedes the missing-noise-generator claim
below. Notebook cell29 explicitly generates71noisy evaluations of one checkpoint
with noise1.2for error and1.175for choices. The earlier claim that this procedure
was absent was our audit error, not an upstream omission. The newly executed
procedure recovers the main behavioral interaction. Older numerical artifacts
are preserved; do not interpret historical text below as the current finding.

Date: 2026-11-22. Scope: original ISC and original human data only. No additional
alternative-feature training, labels, or ISC-CI experiments were run. Prior
scientific artifacts are preserved. Full-paper replication is **not established**;
the broader check found genuine source/provenance gaps and a control mismatch.

## What Was Checked

The live public repository was checked through the GitHub API, not only our local
clone: complete nontruncated tree at `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`,
one branch (`main`), no tags. Its two public commits contain an initial README,
then the current upload. Every notebook source/output cell and Python module was
searched; compiled-cache symbol strings supplied no additional generator/mapping.
The paper's dataset links lead to the same repository files.

The paper inspected is Princeton's hosted revised manuscript, **An Integrated
Model of Semantics and Control**, not the ISC-CI paper. It provides additional
methods absent from executed notebook cells. We do not assume that this public
manuscript is byte-identical to the final journal version; the publisher full
text was not accessible. Sources:
[GitHub](https://github.com/tylergiallanza/IntegratedSemanticsControl),
[Princeton manuscript](https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%2017/isc.pdf).
Raw API responses and the inspected PDF are archived with the replication.

## Results by Experiment

| Component | Result | Interpretation |
| --- | --- | --- |
| Analysis1 conceptual hierarchy | Released ARI .993; fresh1.000 for13categories | Broad category structure recovered under the stated Ward reconstruction; original plot script/NLP vectors absent |
| Experiment1 triplet judgments | Saved CSV170/234=.7265; human majority agreement .7447 | Reanalysis works; manuscript's178/234 is not reproduced by the saved CSV |
| Analysis2A core RSA | Released .3766/.5240; fresh .3674/.5079 | Passes the previously frozen absolute.05criterion; not identical weights |
| Analysis2B model MDS | Reconstructed coordinates do not recover the manuscript's reported size/domain pattern | Exact original plotting/distance recipe and checkpoint provenance unresolved; not claimed replicated |
| Experiment2 human geometry | Size correlations .690/.915 for kind/size; domain AUC .968/.758 | AUC close; size correlations differ from manuscript .60/.95; supplied coordinates analyzed, raw kernel fitting not regenerated |
| Analysis3 feature covariance | Within .5583, across .1087 | Reproduces notebook .56/.11 |
| Analysis3 original size geometry | Released .274/.459; fresh .303/.473 | Same qualitative within/across distinction; Monte Carlo details retained |
| Analysis3 complement control | Released .594/.657; fresh30epochs .182/.367 | Quantitative and null-effect mismatch; not called successful replication |
| Analysis4 task RSA | Released .6003; fresh .6983 | Positive cross-task correspondence recovered; numerical difference larger than core RSA |
| Analysis5 blocked/interleaved learning | Main directional pattern recovered in both groups | Literal code changes non-task weights, contrary to stated frozen-weight method |
| Experiment3/source simulation and human statistics | All72checked ANOVA fields match saved outputs; maximum error <5e-7 | Statistical reanalysis reproduced, not regeneration of noisy71-run simulations |
| Experiment3 existing-checkpoint replay | All1,140trials; mean size error .17846923 | Matches notebook checkpoint result; no new fitting in this replay |
| Experiment3 fresh literal fitting | Mean errors .17947/released-base and .17832/fresh-base | Native .18criterion reached; not a replacement for the71-run noisy table |
| Supplementary response-set control | Original exclusions, log RT and ANOVAs reproduced | Included in the72numeric checks |

These values keep independent evidence levels separate: supplied data reanalysis,
released-checkpoint replay, fresh retraining, and reconstructed manuscript methods.
They are not all equivalent evidence of end-to-end replication. Monte Carlo zero
tail fractions mean no sampled events, not literal zero probability.

## Investigating the Complement Control

The notebook sets `num_training_epochs_comparison=10` in cell0. Cell15 calls
`load_comparison_models(num_models)` without passing that value; the function at
`upstream/IntegratedSemanticsControl/models.py:329-365` defaults to30epochs.

We first used that literal30-epoch loader recipe. After recording the mismatch,
we tested exactly one separately labeled alternative: the declared10epochs,
with the same prespecified ten initialization seeds. No schedule search or
replacement of the primary30-epoch results occurred.

| Control | Within | Across | Directional tail fraction |
| --- | ---: | ---: | ---: |
| Released checkpoints | .5942 | .6572 | .3242 |
| Fresh literal30 | .1816 | .3674 | .0139 |
| Fresh declared10 | .9524 | .9520 | .4809 |

Ten epochs recover a qualitative null, **not** the released numerical geometry.
Training-fit diagnostics on the supplied literal targets further distinguish the
groups: mean positive recall is .800/released, .997/fresh30, and .550/declared10.
Thus absence of the effect in the10-epoch branch cannot be presented as a
successful matched-learning control. Either historical training state or target
provenance differs; exact original epochs cannot be recovered from state dicts.
These results do not identify a unique cause or justify selecting a favorable
checkpoint. Source/initialization variation is not a sufficient blanket explanation.

## Verified Gaps and Discrepancies

- **Triplet names:** the initial whitespace-only audit flagged42. Ten can be
  matched mechanically by case/separator normalization;32still require lexical
  aliases not specified in an explicit released crosswalk. The resulting
 164/234fully mapped trials are flagged separately; no partial subset is passed
  off as the full experiment. No semantic guesses or prediction-based matching.
- **Triplet result versions:** `modAcc` agrees with the saved winner/prediction
  columns and sums to170. Neither `twoDAcc` (172) nor GloVe columns recover178.
  The aggregate file lacks participant-level trials for rebuilding those data.
- **Simulation generation (corrected):** cell29specifies71noisy evaluations of
  the same checkpoint:noise1.2for error and1.175for choices. Earlier audit text
  incorrectly said the generator/magnitudes were absent. Historical RNG and the
  checkpoint linkage to the `_0200.csv` remain uncertain; cell28uses.18stopping
  and cell31reads that saved table rather than cell29's newly generated table.
  The isolated audit executes the generator and separately analyses its output.
- **Frozen weights:** `load_old_model_weights` at `models.py:178-189` changes
  `requires_grad` on state-dict tensors, not live model parameters. Tests confirm
  all live parameters remain trainable; all10non-task parameter tensors change
  in literal control fits. No silent fix was made to obtain a preferred result.
- **Training narrative:** manuscript fixed biases/max-error stopping differ
  from the notebook/default constructor. The code also uses3coarse category
  outputs where the manuscript describes13. We preserved the released recipe
  and recorded these differences instead of claiming literal manuscript fidelity.
- **Alternative checkpoint family:** only two `csc_model_*-nobias` files are
  supplied. Their output biases are not fixed at-2. Both were inspected together
  as a manuscript-motivated diagnostic; neither is silently substituted for the
  notebook's ten-model default family, and their MDS result does not resolve all
  discrepancies. No family was selected by human agreement.
- **Method reconstruction:** Ward/MDS/PC1 analyses follow explicit stated
  choices, but their original plotting implementation is not provided. Failed
  reconstructed numerical fidelity is not automatically a training bug. The
  supplied human axes are essentially already principal-axis rotated; changing
  axes cannot simply be assumed to explain their size-correlation difference.

"Not found" here means absent from the inspected public release/manuscript
links. It is not a claim that the authors never had the files or an accusation
about the research. Dataset/manuscript version drift and unrecorded invocations
remain possible.

## Why the Main Retrained Models Differ

Fresh baseline models have recorded seeds0-9. Original filenames identify model
indices, not known RNG seeds; the source consumes a sequential global random
stream. Initial weights, batch permutations, library versions and original RNG
state are not saved. Released weights have MPS storage provenance; current fits
use CPU. Bootstrap randomness adds separate Monte Carlo variability.

These facts make small core-RSA deviations plausible, not proven harmless.
Released-checkpoint/statistical replay tests distinguish scoring errors from
new-learning variation. The broader control failures above must not be dismissed
as "just seeds." There was no search for semantic seeds matching human outcomes.

## Files and Reproduction

Historical commands below write the older study's report/gate. For the corrected
isolated investigation use `ISC_CLEANROOM_AUDIT.md`; do not regenerate an older
completed namespace merely to replace its historical conclusions.

Artifacts: `ISC-CI_LLM_validation/artifacts/semantic_retraining_isc_paper_20261122/`.
The generated `ISC_PAPER_REPLICATION.md` there records the initial source replay;
this document adds the10-epoch diagnostic and refined32-name mapping audit.
Key evidence includes `notebook_statistic_parity.csv`,
`comparison_training_fit_all_seeds.csv`, `comparison_declared10/`,
`triplet_mapping_audit.json`, `control_paired_tests.csv`,
`experiment3_released_checkpoint_predictions.csv`, literal trial identities,
per-model item predictions, learning curves, draws and three inspected figures.

```bash
export PYTHONPATH=/private/tmp/iscci-paper-deps:/private/tmp/iscci-original-rsa-deps${PYTHONPATH:+:$PYTHONPATH}
export MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ISC-CI_LLM_validation/run_isc_paper_replication.py --stage all --workers 4
PYTHONPATH=ISC-CI_LLM_validation:$PYTHONPATH python -m semantic_retraining.isc_paper_figures
```

Temporary local dependencies: pingouin0.5.5 and pandas_flavor0.7.0 for ANOVA;
compatible llvmlite for existing Numba. No global environment was changed.
The standard stages verify source hashes and reuse completed experiment fits.
The declared10diagnostic is a separate one-off script/source artifact; do not
overwrite its completed namespace with a different execution.

Further default alternative-feature training now fails closed at the full-ISC
replication check. Existing alternative fits are preserved, not deleted. There
is no claim that every experiment replicated. The available source reanalyses
and documented gaps can now be reviewed explicitly before choosing a subsequent
scientific protocol. No thresholds/labels were tuned using human outcomes.
