# Sampler and Loss Audit

The actual four-seed unified models use capacity_exposure.fit with
RareFeatureDataset. Historical min4 models use the equivalent CICODataset on
inventories with at least four positives; rare capping is then never needed.
No original implementation was modified. File/function references below refer
to the preserved sources pinned in input_hashes.json.

- iscci_validation/dataio.py:CICODataset.__getitem__: context and requested shot
  draws, negative/positive permutations, support/query padding.
- semantic_retraining/rare_feature_sensitivity.py:RareFeatureDataset.__getitem__:
  cap actual shots, pad by effective size, fixed query length even for singletons.
- iscci_validation/modeling.py:CICOModel.losses: separate mean CE and BCE terms.
- semantic_retraining/capacity_exposure.py:fit: .5task+.5(support+query), no new fit.
- semantic_retraining/unified_training.py:context: actual registered matrix/order,
  frozen epoch40 encoder, capped-support dataset,400epochs.
- iscci_validation/simulations.py:score_arguments and
  model_similarity_context_predictions: original singleton padding, argument
  logits, option-conditioned contexts, softmax(.5logit), original LCA.

The manuscript pp20-26 describes two supports, one positive/one negative query
and summed task/query losses. Its pp90-94 motivate inferred contexts/size effects
but do not supply an additional fitted prior. We implement that generative protocol
separately, without pretending it is the released exhaustive-query distribution.

The legacy item/trial wrapper rejects missing predictions. Exact inference can
legitimately be undefined, so the new item-only wrapper reuses its item IDs and
original argument scorer while preserving NA and explicit coverage. A parity test
checks exact equality on defined items. No historical scorer was changed.

## Exact Source Locations

```text
                                           file                             function  line  end_line
                     iscci_validation/dataio.py                          __getitem__   117       140
                   iscci_validation/modeling.py                               losses    52        76
semantic_retraining/rare_feature_sensitivity.py                          __getitem__    64        77
       semantic_retraining/capacity_exposure.py                                  fit    85       133
        semantic_retraining/unified_training.py                              context    70        94
                iscci_validation/simulations.py                      score_arguments    19        70
                iscci_validation/simulations.py            _lca_choice_probabilities   303       344
                iscci_validation/simulations.py model_similarity_context_predictions   352       388
```

The unchanged released SCM function receives numerical float copies of the binary matrix and an index explicitly named Name, matching its input contract. This avoids its integer in-place division error without changing any cell value or editing upstream code. Inputs are evaluated in batches smaller than228 to avoid its equal-shape paired-versus-cross-matrix ambiguity. Tversky remains single-premise only.
