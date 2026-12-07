# ISC Clean-Room Audit

2026-11-22. Original ISC only; no ISC-CI or new LLM-feature training. This report
supersedes earlier claims that the noisy behavioral generator was missing.

## Bottom Line

**The released ISC code recovers its principal checkpoint-backed findings in an
isolated environment. Our wrapper matches that code numerically. Fresh training
recovers the main RSA closely, but not every released control result.** It is
incorrect to summarize this as either complete replication or a general failure
to reproduce ISC. Some earlier concern was caused by our own incomplete audit.

## 1. Original Repository in Isolation

Created a separate virtual environment without system-site packages and used
Python `-I`, ignoring `PYTHONPATH`/user-site packages. Modules were directly
imported from independent copies of the verified public release, not extracted
through our training/evaluation adapters. No original `.py`, data or checkpoint
file changed. All 78 public release files match the live pinned Git tree.

Two notebook executions retained original cell indices and saved outputs:

- **Literal native-MPS run:** original scientific cells unchanged, including
  original training bugs. Ran through cell32; cell33 fails because modern pandas
  attempts to average text columns. Supplied checkpoints loaded successfully;
  none was silently replaced by loader fallback training.
- **CPU-compatible full replay:** all **27 code cells completed without errors**.
  Changes were limited to CPU checkpoint deserialization, explicit MPS-to-CPU
  constructor/device selection, and pandas1-style numeric-only grouped means.
  Original scientific modules were not edited. Every compatibility operation is
  recorded in `compatibility_changes.json`.

Both executions add a disclosed seed/thread prelude and read-only observer cells
that save intermediate results. This is not the unrecovered historical software
environment: notebook metadata identify Python3.10.10; our isolated runtime is
Python3.11.8, Torch2.8.0, NumPy2.2.6, pandas2.3.2, SciPy1.16.1, Numba0.62.1,
llvmlite0.45.1, Plotly5.24.1 and pingouin0.5.5. Full transitive pins are saved.

| Released-checkpoint analysis | Native MPS | CPU-compatible |
| --- | ---: | ---: |
| Independent RSA | .376607 | .376642 |
| Dependent RSA | .524046 | .524007 |
| Size geometry within/across | .27400 / .45838 | .27400 / .45838 |
| Complement geometry within/across | .59592 / .65770 | .59592 / .65770 |
| Complement directional tail | .32767 | .32767 |
| Task RSA | .600246 | .600246 |
| Existing behavioral checkpoint MAE | .178469227 | .178469233 |

Feature size covariance rounds to .56/.11; literal blocked adaptation changes
within geometry .21 to .08 and across .40 to1.20; interleaved changes .21 to.16
and .40 to.33 in both backends. These recover the source's principal patterns.
Literal adaptation updates non-task weights; it must not be described as a
successful demonstration of the manuscript's frozen-weight mechanism.

### Correction: The Noisy Generator Was Present

Original notebook cell29 explicitly evaluates **one checkpoint71times**:

```python
errors = calc_model_error(simulation_model, train_x, train_y, noise=1.2)
preds = simulation_model(train_x, noise=1.175)
```

Noise is added after the sigmoid, separately for errors and choices. There are
not71independently trained networks. The earlier claim that the generator/noise
magnitudes were unavailable was our audit error. Its source bytes were unchanged
throughout the earlier investigation; this was not a newly uploaded author fix.

Cell31 reads the archived CSV rather than the new in-memory simulation table.
We therefore saved cell29's actual new outputs and reran the original analysis
cells31-33 with only their table path redirected. The incongruent-size category
contrast is `category-match minus category-mismatch`; the interaction below is
that contrast in blocked minus interleaved conditions.

| Data | Error-measure interaction | p | Choice-error interaction | p |
| --- | ---: | ---: | ---: | ---: |
| Archived table | .03522 | .00334 | .09479 | 6.81e-13 |
| New native-MPS noise draws | .05258 | .000239 | .11775 | 5.11e-15 |
| New CPU noise draws | .04879 | .000808 | .09113 | 9.54e-13 |

Each table has80,940rows =71repeats x1,140trials. The main interaction recovers
without choosing new noise levels. These are qualitatively similar stochastic
replications, not exact regeneration of historical random draws. All eight
archived-table ANOVA outputs independently recomputed here match our previously
saved numeric tables exactly. Historical RNG and the exporting checkpoint's
.18-versus-.20 stopping provenance remain uncertain, not the recipe's existence.

### Fresh Training Using Only Original Imports

Separately invoked the original `load_isc_models` and `load_comparison_models`
retraining branches:10new main and10new comparison models,30epochs, original
targets/architecture/optimizer, CPU, one global sequential RNG stream initialized
to20261122. No adapters or repaired-control helpers are imported by this stage.

| Analysis | Released replay | Isolated fresh training |
| --- | ---: | ---: |
| Independent RSA | .37664 | .36541 |
| Dependent RSA | .52401 | .50774 |
| Complement within/across geometry | .59592 / .65770 | .14984 / .22913 |
| Mean complement directional tail | .32767 | .04226 |

The main RSA is close. The complement-control null is not recovered under fresh
fixed30training, even with no project training adapter involved. This remains a
training-history/released-artifact discrepancy, not proof of a particular cause.
No epoch, seed, noise, loss-weight or architecture search followed these results.
Training's Torch/NumPy stream is fixed; fresh evaluation retains the source's
stochastic Numba bootstrap, whose historical RNG state is not recovered. Saved
draws support the reported numbers; a new execution need not reproduce every
Monte Carlo digit.

Both notebook runs also perform20literal A5fits each. Total new full-protocol
fits in this audit:40A5adaptations +20main/comparison fits; optimizer-parity
diagnostics additionally perform short updates, not new scientific conditions.

## 2. Direct Numerical Parity

Compared direct original imports against our existing original-target adapter
and definition-loading runner, in the isolated environment:

- Every input and target: main7,057x2,896; comparison14,114x2,896.
- Identical seeded initialization and all initial parameter tensors.
- Logits, BCE loss, every gradient, updated parameters, and Adam state for three
  fixed minibatches; also parameters after a full, identically ordered epoch.
- Both main biased and original comparison no-hidden-bias constructors.

**344checks passed with maximum absolute difference0.** This strongly argues
against a computational error introduced by our training wrapper in these paths.
It does not equate intentionally reduced/Qwen-labeled data with original targets.

## 3. Independent Scoring and Arithmetic

Standalone scoring directly deserializes checkpoint tensors, computes affine/
sigmoid representations and cosine similarities, and checks object/feature
dimensions. It does not import original model/evaluation functions or our old
evaluation helpers. NumPy64also checks rounding against Torch32.

All **20,592** prior item-level trace choices match; maximum margin difference
is **9.99e-16**. Saved native hub activations also match exactly. No evidence of
an option swap, sign error, mismatched hub activation or copied accuracy count
was found in these checks. Ensembles average RDMs, never hidden coordinates.

The original CSV independently gives170/234=.726496, not the manuscripts'
178/234=.760684. Default released-ensemble reconstructed agreement is154/234
=.65812; the isolated freshly trained ensemble gives155/234=.66239. Fresh
individual-model means are about.644. These remain below the archived predictions.

The two `nobias` checkpoints yield ensemble166/234=.70940, but do not reproduce
the saved choice vector. Across both default and `nobias` families the closest
single checkpoint still differs on44/234archived choices. The otherwise-unused
main indices10-19 were also audited: no exact archive match. This is artifact
provenance checking, not selecting a checkpoint by human accuracy.

All four explicit identity mappings remain available; only variant3is one-to-one
across distinct requested names. No missing trials are dropped. Broader/narrower
qualifier aliases remain assumptions, so an exact author crosswalk is still useful.

## 4. Publication and Artifact Versions

See [publication provenance](ISC_PUBLICATION_PROVENANCE_CHECK.md) for sources,
checksums, complete checkpoint inventory and figure-to-loader evidence.

- Verified all three OSF primary-file revisions. The Princeton PDF exactly
  matches revision3; all three contain178/234, so that mismatch predates the
  revised manuscript. It is not a demonstrated copy-editing change between them.
- Final journal identity is verified: DOI10.1037/rev0000485, *Psychological
  Review*132(5),1128-1177. **Final full text/supplement access failed (APA403).**
  We cannot yet claim to have checked every final-journal number; attachment was
  requested. No inaccessible page is represented as inspected.
- Live public release matches all78local files, including60checkpoint files.
  The default main/comparison/behavioral loader families are identified. State
  files do not authenticate their historical epoch/seed recipe or identify which
  unavailable triplet/MDS script produced every figure.
- Manuscript fixed biases/stopping/13category outputs differ from the release's
  trainable biases/fixed30/3category outputs. These are genuine documented
  differences, not evidence that our wrapper introduced them.

## Consequences and Remaining Questions

Do not discard the pipeline or attribute the remaining discrepancies to code
volume. Main training parity is exact and source checkpoint replay works. Also
do not claim full fresh-training/published-behavior equivalence: complement
retraining, triplet artifact identity, final-journal access and MDS provenance
remain unresolved. Repaired frozen controls are separate from literal release
reproduction, not evidence that the literal source cannot recover its effects.

The most useful author questions are now specific: which checkpoints/script
generated `ircosPred`, what training invocation produced the selected comparison
weights, and whether final-journal methods correct the manuscript/release
differences. No authors were contacted and no additional experiments followed.

Corrected documentation changes the discrepancy-ledger hash. The older practical
review is deliberately stale and fails closed; it is not silently refreshed to
authorize LLM-feature training. Earlier checkpoints/numerical artifacts and
scientific modules remain unchanged.

## Reproduction and Locations

Execution artifacts: `ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v2/`.
Publication evidence and the isolated environment reside under the adjacent
`isc_cleanroom_20261122_v1/`; v1held setup only, while v2adds explicit CPU backend
forcing on MPS-capable hardware. No v1notebook scientific result was replaced.

```bash
PY=ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v1/venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage prepare
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage parity
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage literal
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage cpu_replay
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage fresh
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_noise_reanalysis.py
```

Notebook commands require local Jupyter sockets; literal MPS also requires actual
MPS access. Completed scientific runs refuse overwrite. Reproduce in a new audit
version; install the saved `environment.json` requirements in a new venv, not
system-site packages. The source runner is hash-pinned by `protocol.json`.
Independent scoring commands and integrity evidence are recorded in SCRATCHPAD.
Tests:312passed in30.49s, including RED-to-GREEN new audit/scoring/recipe tests.
