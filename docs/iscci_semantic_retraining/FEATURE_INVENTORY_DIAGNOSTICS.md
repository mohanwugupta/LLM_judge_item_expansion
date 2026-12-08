# V4-B Feature Inventory Diagnostics

Read-only offline analysis requested after the capacity/exposure pilot. No
labels, feature matrices, cutoffs, training settings or historical results changed.
No API calls, model downloads, neural-model fitting or behavioral reruns.

Current reader-facing output:
[Report](../../ISC-CI_LLM_validation/reports/semantic_retraining_feature_inventory_20261207_v3/RESULTS.md).

## Main Findings

- V3.1-B generation already has12,773/15,145 singleton descriptions(84.3%) over
  the350 original objects. Source-only V4 judging leaves12,403/14,737 nonempty
  columns singleton(84.2%). The skew did not originate in the ISC-CI subset.
- Current293-row V4-B has10,070/12,434 singletons(81.0%). The original human
  matrix, after its>3-rater threshold but before prevalence filtering, has
  526/1149 singletons(45.8%). These are descriptive distributions, not matched
  elicitation/sampling protocols.
- Only123 current singleton descriptions had multiple positives at350 objects;
  9947 were already singleton there. The inherited projection reuses13 source
  rows: deduplicating to280 source identities gives10,553 singletons(84.9%) and
  436 features with>=4 positives, versus490 under the preserved293-row convention.
  This is a diagnostic, not a modification to that convention or alias mappings.
- Across12,434 descriptions, there are1713 distinct binary applicability
  patterns. The10,070 singleton descriptions occupy267 patterns. Identical
  recorded coverage is not evidence of semantic synonymy.
- Examples illustrate multiple possibilities: skateboard has both `can be noisy
  on pavement` and `can be loud on pavement`; dungarees has `Have a bib front`,
  `bib front`, and `a bib front`. Other descriptions are genuinely specific,
  while potentially shared properties are only recorded for one object.
  These examples do not quantify the proportion of true paraphrases.

## Maps and Interpretation

Applicability PCA:12434 feature observations by293 binary object variables,
centered, NOT z-scored. First two PCs explain2.36% of variance. The490-feature
original-cutoff subset is independently refitted; its first two PCs explain
8.32%. Axes are not directly comparable. Point area scales with pattern
multiplicity; singleton inset shows the compressed267-pattern region. Do not
infer natural semantic clusters from this low-dimensional view.

Text map: TF-IDF words/bigrams, min_df2, sublinear TF, L2;50D truncated SVD,
then L2 normalization and KMeans12,n_init10,seed20261207. Negation retained.
Display uses the first two LSA components (about1.5% of variance), NOT neural
semantic embeddings or full50D clustering distances.12 is a descriptive choice,
not evidence that the inventory has exactly12 natural categories. Most groups
remain singleton-dominated(about72%-88%). Word choices/grammatical frames explain
some groups; no automated semantic labels or concept merges are inferred.

This suggests inspecting paraphrase fragmentation AND missing cross-object
coverage before assuming the inventory contains12,434 independent semantic
dimensions. It does not justify merging different properties just because they
share an object, or filtering based on the human behavioral benchmark.

## Files and Reproduction

The report includes PNG/PDF figures, exact/cumulative histograms, all feature
descriptions and positive objects, source categories, PCA scores/loadings,
lexical coordinates/groups, centroid examples, seeded singleton samples and
per-object singleton counts. Each output and input is hash recorded. No hidden
coordinates from independently trained cognitive networks are compared here.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_feature_inventory_plots.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
  .venv/bin/python ISC-CI_LLM_validation/plot_feature_inventory.py --version v3
```

TDD: RED missing plotting module; GREEN4 tests, covering prevalence/empty
columns, exact pattern duplicates and PCA orientation/reconstruction, complete
nonconflicting ID/text joins, deterministic lexical coordinates and negation.
Visually checked all figures. v1/v2 are preserved display drafts; v3 is the
reader-facing version with corrected legend/label placement. Training and
applicability data are identical across these display iterations.
