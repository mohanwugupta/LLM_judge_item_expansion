# Experience Distributions and Exact Inference

Start with EXPERIMENT_1_2_RESULTS.md, EXPERIMENT_2_3_RESULTS.md and
THEORETICAL_SYNTHESIS.md. Every figure has a source table. Actual training
posteriors are NOT projected common-domain posteriors. Bayesian predictions are
stored once per inventory/variant; condition_prediction_map.csv maps checkpoints
to them. No network training, provider calls, random feature environments or new
responses were generated. Stop after1.2/2.3.

Reproduce from the repository root with published prior bundles restored:
```
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/iscci-experience-mpl
.venv/bin/python -m semantic_retraining.experience_pipeline --stage all
.venv/bin/python -m semantic_retraining.experience_pipeline --stage publish
```
The all stage validates, analyzes, probes frozen checkpoints, scores original
items, computes paired uncertainty, reports and finalizes; it cannot train or call
a provider. Existing completion markers verify cached outputs. Changed scientific
inputs require a new version. Manuscript unsupported inputs, exact zero-likelihood
cases, and static incompatible context comparisons remain explicit NA.
