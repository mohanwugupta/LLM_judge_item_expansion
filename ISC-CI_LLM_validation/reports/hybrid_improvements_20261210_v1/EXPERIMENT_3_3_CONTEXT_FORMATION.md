# Experiment 3 3 Context Formation

Immediate question: What support information is obscured by compressed means?

Higher-level purpose: Test a minimal extension of ISC-CI context formation.

Competing explanations: information accessibility, computational application, distributed generalization, reliability-sensitive integration, and support information versus capacity.

## Results And Interpretation

Exact collision-pair count ranges across frozen sources/seeds:

| representation   |   min |   max |
|:-----------------|------:|------:|
| ISC64            |     0 |     0 |
| PCA64            |     0 |     0 |
| SVD64            |     0 |     0 |

These counts concern bit-identical native padded pooled inputs, not all approximately similar inputs. Approximate nearest-neighbor comparisons and native query errors are in pooling_nearest_supports.csv.gz. Large target differences at short input distances imply accessibility challenges, not impossibility.

The synthetic equal-mass collision imposes .25 mean query squared error; the product resolves the constructed positive example. Mean+product still fails for coordinate-rearranged pairs, so it is not an injective set representation. A binary raw-feature mean with known cardinality already recovers exact conjunction. P1/P2 add128/8320 parameters; count, scaling and capacity remain alternative explanations. Three-premise human probes are explicitly out of the one/two-support training domain.

## Limitations

Appending dimensions changes capacity and input scales; fewer approximate collisions alone is not a behavioral improvement.

## Falsifiable Prediction

If cardinality rather than conjunction is decisive, P1 should recover the effect without P2's extra product coordinates.

Machine-readable predictions, paired cluster/seed/draw intervals, multiplicity correction, coverage, original scoring checks and figure sources accompany this report. Human outcomes were not used to revise matrices, decoder regularization, gates or training settings.
