# Information Preservation Through Learning

Immediate question: What becomes accessible after semantic learning?

Theoretical purpose: Distinguish compression and task-dependent reorganization, rather than equating cosine with information.

All macros below are descriptive; dataset-specific paired estimates and intervals are in paired_contrasts.csv. Missing correlations are not zero. Scientific conclusions are restricted to these environments, probes and controls.

Competing accounts predict equivalent low-dimensional readouts (compression), selective ISC advantages (task organization), or statistical/raw advantages (bottleneck).

- human350: mean known-object feature accessibility ISC r=0.709, PCA=0.902, target-SVD=0.899.
- v6277: mean known-object feature accessibility ISC r=0.624, PCA=0.806, target-SVD=0.804.
- nova277: mean known-object feature accessibility ISC r=0.635, PCA=0.667, target-SVD=0.672.
- nova787: mean known-object feature accessibility ISC r=0.624, PCA=0.672, target-SVD=0.674.
- B1_draw0, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.146r); smallest Lexical Attributes (-0.359r). These are selected descriptive contrasts, not independent confirmatory findings.
- B1_draw1, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Introspective Attributes (-0.163r); smallest Taxonomic Category (-0.246r). These are selected descriptive contrasts, not independent confirmatory findings.
- B1_draw2, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.132r); smallest Lexical Attributes (-0.341r). These are selected descriptive contrasts, not independent confirmatory findings.
- B2_draw0, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.149r); smallest Lexical Attributes (-0.284r). These are selected descriptive contrasts, not independent confirmatory findings.
- B2_draw1, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.126r); smallest Lexical Attributes (-0.296r). These are selected descriptive contrasts, not independent confirmatory findings.
- B2_draw2, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.129r); smallest Taxonomic Category (-0.254r). These are selected descriptive contrasts, not independent confirmatory findings.
- nova277, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Lexical Attributes (+0.016r); smallest Introspective Attributes (-0.043r). These are selected descriptive contrasts, not independent confirmatory findings.
- nova787, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Lexical Attributes (-0.038r); smallest Situational Attributes (-0.054r). These are selected descriptive contrasts, not independent confirmatory findings.
- nova787_matched_vocab, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Lexical Attributes (-0.039r); smallest Situational Attributes (-0.065r). These are selected descriptive contrasts, not independent confirmatory findings.
- nova787_verified_aux, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Taxonomic Category (-0.029r); smallest Introspective Attributes (-0.055r). These are selected descriptive contrasts, not independent confirmatory findings.
- random277, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.117r); smallest Lexical Attributes (-0.336r). These are selected descriptive contrasts, not independent confirmatory findings.
- v5277, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Introspective Attributes (-0.067r); smallest Situational Attributes (-0.322r). These are selected descriptive contrasts, not independent confirmatory findings.
- v6277, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference Entity Attributes (-0.156r); smallest Lexical Attributes (-0.338r). These are selected descriptive contrasts, not independent confirmatory findings.

Raw target/near-duplicate columns are removed. Learned representations saw targets, so these results measure accessibility, not feature discovery. Identical-target NOVA readouts and exact-versus-near exclusion sensitivity are saved separately. Principal subspaces are compared in object space only; mode energies quantify reorganization without neuron alignment. Original triplets use every existing audited mapping and report exclusions.

Alternative explanations and limits: One selected feature per numeric task group is limited coverage. Original human task names cannot be verified. Linear probe failure is not information absence. Full-domain and common-domain geometry remain separate. Held-out-feature ISC retraining was not performed and no held-out-feature discovery claim is made.

Falsifiable next prediction/test: If ISC benefits reflect task organization rather than compression alone, its task-specific accessibility advantage should survive matched readouts on additional preregistered target properties.
