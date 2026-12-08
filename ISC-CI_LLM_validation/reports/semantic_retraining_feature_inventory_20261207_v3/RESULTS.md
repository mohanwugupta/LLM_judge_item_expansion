# V4-B Feature Inventory: Prevalence and Structure



Current ISC-CI matrix:293 rows,12,434 features,17,691 positive cells. 10,070 features (81.0%) have exactly one positive row.

The original350-object judged source already contains12,403/14,737 nonempty singleton columns (84.2%). Stage2 projection is not the sole source of the skew.

123 current singletons had more than one positive at350 objects; the remaining9,947 were already singletons. Raw-generation, judged, projected, unique-source and human distributions are exported separately.



## What the Maps Mean



Applicability PCA treats features as observations and object membership as the293 variables. Columns are centered but not standardized. All10,070 singleton feature descriptions occupy just267 distinct applicability patterns. That collapse is algebraic, NOT proof that their meanings are synonymous.

Across the full inventory there are1,713 distinct applicability patterns. The first two PCs retain2.4% of full-inventory variance; the shared-only refit retains8.3%. Two-dimensional proximity is an incomplete summary, not a cluster-validity test. The two PCA panels are separate fits and have noncomparable axes.

Point sizes reflect how many descriptions have exactly the same recorded membership. Lexical clusters instead use description wording (TF-IDF/50D LSA/KMeans12). The12 groups are a descriptive choice, not discovered ground-truth categories; the2D lexical display is not the full clustering space. This is not a neural semantic embedding. No concept merges or feature labels are inferred or changed.



## Limitations



Source-only operational zeros include unjudged cells; singleton coverage is not verified biological/physical uniqueness. The inherited293-row projection reuses13 of280 source rows and has previously documented unverified aliases. A280-unique-source distribution is included, but displayed object names and categories do not repair those mappings.

Human comparison: original293-object counts thresholded at>3 human raters, BEFORE its feature-prevalence cutoff; nonempty features only. This differs from LLM free generation/judging and is a descriptive comparison, not a matched sampling experiment.

No paid calls, feature collection, training, behavioral evaluation, threshold optimization or changes to previous results were performed.



## Outputs



- 01_feature_prevalence.png/pdf: exact prevalence, source/projection comparison, cutoff survival and per-object singleton counts.

- 02_applicability_pca.png/pdf: all-feature and original-cutoff PCA plus variance spectra.

- 03_description_lexical_map.png/pdf: text-based descriptive clusters and singleton proportions.

- feature_catalog.csv.gz: ALL feature descriptions, positive rows, categories, memberships, pattern counts and projections.

- CLUSTER_EXAMPLES.md and singleton_examples_stratified.csv: centroid examples and seeded within-cluster singleton samples.



Reproduce from repository root:

`.venv/bin/python ISC-CI_LLM_validation/plot_feature_inventory.py --version v3`
