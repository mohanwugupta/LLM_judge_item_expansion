# Primary-Source Review and Theoretical Rationale

## Sources and Status

The supplied `Semantic_Cognition_Theory_Note.docx`, `deep-research-report (7).md`
and complete `mega_prd.md` were reviewed. The attached execution instructions
restrict this implementation to Phase 0 and Experiment 1.1. Supplied search-citation
tokens are not treated as verified references. The sources below ground the
interpretation; none supplies evidence that a particular statistic causes our
observed behavioral differences.

The original ISC manuscript was read from the preserved Princeton revised PDF
under `artifacts/isc_cleanroom_20261122_v1/publication/`, particularly its semantic
training and control-learning methods. The provided January ISC-CI manuscript was
reviewed for context inference, training, behavioral construction and theoretical
limitations. PDF pagination is not assumed to match printed pagination.

## Coherent Covariance and Learned Organization

[Rogers and McClelland's author-hosted book manuscript](https://web.stanford.edu/~jlmcc/papers/RogersMcCBook_7_03.pdf)
develops semantic organization through learning structured covariation. Its
discussion of coherent covariance and context-dependent induction motivates
measuring systems of properties, rather than inventory size alone. This is not
a claim that coherence necessarily requires an irreducible three-way interaction.

[McRae, de Sa and Seidenberg (1997)](https://cseweb.ucsd.edu/~gary/PAPER-SUGGESTIONS/mcrae-desa-mss-jep-gen-1997.pdf)
investigate feature intercorrelations and semantic behavior. Their precedent
supports distinguishing individual feature relations from a global geometry
correlation. [Billman and Knutson (1996)](https://pubmed.ncbi.nlm.nih.gov/8901345/)
show that correlated systems of attributes matter for category learning. Neither
finding licenses treating our one randomized feature matrix as a replicated
environmental intervention.

[Saxe, McClelland and Ganguli (2019)](https://arxiv.org/abs/1810.10531)
analyze how statistical modes of an environment shape learning in deep linear
networks. Spectral participation ratios are therefore useful organizational
descriptors, not an exact theory of our nonlinear, task-supervised networks or
their human-task accuracy.

## Representation, Control and Inference

[Lambon Ralph and colleagues (2017)](https://pubmed.ncbi.nlm.nih.gov/27881854/)
distinguish conceptual representation from controlled retrieval. This motivates
separating raw memberships, pretrained hubs and context-dependent behavior.
Failure at a downstream readout is not proof that the representation lacks the
relevant information.

[Xu and Tenenbaum (2007)](https://pubmed.ncbi.nlm.nih.gov/17500627/)
and [Kemp and Tenenbaum (2009)](https://pubmed.ncbi.nlm.nih.gov/19159147/)
make sampling assumptions and structured prior knowledge consequential for
generalization. They motivate an explicit boundary: uniform weighting over
compatible features in this experiment is a descriptive diagnostic, not the
posterior implied by the actual episode sampler. No Bayesian or full analytic
experience-distribution implementation was added.

## Identifying Beyond-Pairwise Information

[Schneidman, Still, Berry and Bialek (2003)](https://arxiv.org/abs/physics/0307072)
formalize information beyond lower-order marginals using maximum-entropy
distributions. We implement the three-variable case, not a global fit to thousands
of features. A parity distribution and an exact pairwise-only model distinguish
this quantity from conjunction counts, conditional mutual information and
correlation clusters. Finite-object sampling and smoothing require calibration;
24 calibrated triples per view cannot exclude higher-order effects elsewhere.

## Dataset and Original-Implementation Qualifications

[Original ISC repository](https://github.com/tylergiallanza/IntegratedSemanticsControl)
and [original ISC-CI repository](https://github.com/tylergiallanza/IntegratedSemanticsControlContextInference)
are already preserved locally and audited by the existing pipeline. This analysis
reuses their verified inventories and frozen behavioral evaluations, rather than
inventing a replacement benchmark. The two human matrices are different sources:
350 objects/2,541 Stage 1 features versus 293 objects/385 retained context features.
The original numeric Stage 1 task groups do not have a verified semantic-name
dictionary; the collection taxonomy is not silently substituted.

The ISC-CI manuscript's brief method description and released implementation are
not interchangeable. The code-derived context eligibility, source binarization,
training episodes and actual registered feature inventories are reported
explicitly. The nonmonotonicity stimuli were selected to distinguish models;
their agreement is not an unbiased sample of arbitrary human induction problems.
Existing common-item analyses also have fewer than the full 80 stimuli.

[NOVA's primary publication](https://doi.org/10.1111/tops.70037)
and [preprint](https://arxiv.org/abs/2505.10718)
describe an LLM-assisted large-scale resource with human validation, not exhaustive
human judgments for every binary cell. The released local table contains 787
concept rows despite the publication's 786-concept description; no row is silently
discarded to reconcile that discrepancy. Detailed original category metadata are
verified for only 277 of those rows. Operational zeros and unjudged cells are not
equivalent to confirmed human negatives.

## Implications for This Experiment

The theory note's environmental-information question is made operational through
competing, falsifiable explanations. Equal margins, close norm RDMs, coherent
covariance, irreducible dependence, context competition and learned accessibility
are distinct claims. Evidence and contrary evidence are recorded separately in
`evidence_table.csv`; at most three follow-up interventions are proposed, not run.
The broader framework in the PRD remains a research program, not a conclusion
established by these seven overlapping source inventories.
