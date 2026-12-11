# Computational Manifest

Immediate question: Was the planned computation completed faithfully?

Higher-level purpose: Make all conditions and resource costs reproducible.

Competing explanations: information accessibility, computational application, distributed generalization, reliability-sensitive integration, and support information versus capacity.

## Results And Interpretation

72 unconditional fits:12ISC40,36intermediate CI400,24pooling CI400. References reused:32frozen context models. Training profile estimate=2.07serial hours, excluding analyses. Actual gates, source hashes, native sampler prefixes and resumption states are preserved. The complete deduplicated fit_manifest.json, versioned active code registry, registry.json, conditional/manifest.json and resource_progress.json are retained in the versioned artifact directory. Publication archives include their exact bytes, final checkpoints and Adam/RNG states; intermediate checkpoints remain local. The initial wide-table aggregation reached 9.95GB and triggered the6GB memory safeguard. It was resumed in a fresh process with column-restricted categorical readers; no model was retrained, no cap was raised, and the historical violation remains recorded.

## Limitations

Profile estimates are not a wall-time guarantee. Small learned readouts use2048training episodes, not CI400 exposure; model_parameters.csv reports unmatched pooling capacity.

## Falsifiable Prediction

Hash and original-scorer parity gates must pass on restoration before reuse.

Machine-readable predictions, paired cluster/seed/draw intervals, multiplicity correction, coverage, original scoring checks and figure sources accompany this report. Human outcomes were not used to revise matrices, decoder regularization, gates or training settings.
