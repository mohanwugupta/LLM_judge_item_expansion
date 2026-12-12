# Sampling RED And GREEN

RED: the initial sampling suite failed collection with ModuleNotFoundError for
environment_interactions_sampling (exit 2). The shared-study suite independently
failed collection on the missing study module (exit 2). Implementation followed.

GREEN: eight tests passed in 2.73 seconds. A further native prefix/resume parity
test increased the combined total to nine tests, passing in 2.76 seconds. Tests
cover strictly positive priors, inverse-Simpson concentration, exact shuffled
weight multisets, Experience posterior parity, actual native sampler Monte Carlo
exposures, model-specific frozen embedding preservation, exact uniform RNG/arrays,
nonuniform optimizer/RNG resume, atomic completion tamper detection and semantic
fit identity. The final combined preflight log is authoritative for integration.

Refactor: retain native fit and original behavioral helpers; only the first
context-index RNG draw changes for a nonuniform prior. Uniform bypasses p= in
numpy.choice, preserving the release RNG path exactly.
