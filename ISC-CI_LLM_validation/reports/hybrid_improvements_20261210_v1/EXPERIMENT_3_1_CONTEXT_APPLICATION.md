# Experiment 3 1 Context Application

Immediate question: Is hybrid improvement information accessibility or application?

Higher-level purpose: Localize query computation within ISC-CI.

Competing explanations: information accessibility, computational application, distributed generalization, reliability-sensitive integration, and support information versus capacity.

## Results And Interpretation

- human_original: native similarity 0.541 (36 defined dataset/seed statistics); explicit hybrid 0.524 (36 defined dataset/seed statistics); object-disjoint reconstructed hybrid 0.288 (36 defined dataset/seed statistics).
- human_unified: native similarity 0.540 (36 defined dataset/seed statistics); explicit hybrid 0.637 (36 defined dataset/seed statistics); object-disjoint reconstructed hybrid 0.399 (36 defined dataset/seed statistics).
- v6: native similarity 0.528 (36 defined dataset/seed statistics); explicit hybrid 0.603 (36 defined dataset/seed statistics); object-disjoint reconstructed hybrid 0.354 (36 defined dataset/seed statistics).
- nova: native similarity 0.494 (36 defined dataset/seed statistics); explicit hybrid 0.496 (36 defined dataset/seed statistics); object-disjoint reconstructed hybrid 0.379 (36 defined dataset/seed statistics).

Of 7320 dataset-specific paired comparisons, 242 have Holm p<.05. These are not independent votes. Full intervals, missing statistics, task measures and coverage are in paired_contrasts.csv and coverage.csv.

Reconstruction MSE by environment/mode: {('human_original', 'known'): 0.0257432468368383, ('human_original', 'oof'): 0.03846807509953406, ('human_unified', 'known'): 0.012827252656302962, ('human_unified', 'oof'): 0.020894385478743754, ('nova', 'known'): 0.037471731050386974, ('nova', 'oof'): 0.05782691191059988, ('v6', 'known'): 0.01271218010209492, ('v6', 'oof'): 0.021004544480178022}. Known-object and object-disjoint estimates answer different questions.

## Limitations

Explicit versus reconstructed access and a three-parameter learned control do not uniquely identify all information in native hidden states.

## Falsifiable Prediction

If computation alone explains the gain, analytic application should retain an advantage with identical membership access on a new held-out environment.

Machine-readable predictions, paired cluster/seed/draw intervals, multiplicity correction, coverage, original scoring checks and figure sources accompany this report. Human outcomes were not used to revise matrices, decoder regularization, gates or training settings.
