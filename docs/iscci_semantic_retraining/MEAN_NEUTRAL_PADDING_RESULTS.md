# Mean-Neutral Padding Results

Date: 2026-11-03. Interpretive summary of the completed, frozen intervention;
not a new training protocol. All six conditions, four existing checkpoints each,
80 original nonmonotonicity items and the existing 1,317 supports were evaluated.

## Conclusion

**The mean/count-input effect explains most of the observed released-versus-new-
human preference reversal under this specified intervention.** The preference
gap falls from **50.0 percentage points** to **2.2 points**, with paired gap change
**-47.8 points [95% interval: -64.4, -28.8]**. The remaining gap's interval is
[-2.8, 7.2] points; this is not a formal equivalence result.

This is a large within-checkpoint mechanistic effect, **not evidence that this
is a better architecture or a recovery of native human-behavior validity**.
Mean-neutral padding is out of distribution. Its broad probe effects and high
preference even in the random-feature condition make a generic singleton-promoting
effect a serious part of the interpretation. No causal percentage is assigned.

The machine-generated full tables, context/gate intervals, source data and figures
are in the [versioned detailed report](../../ISC-CI_LLM_validation/reports/semantic_retraining_mean_neutral_padding_20261103/MEAN_NEUTRAL_PADDING_RESULTS.md).
This document supplies the results-specific interpretation; the command below
regenerates the numerical report without retraining, not this authored synthesis.

## Preferences and Choice Changes

Means [95% crossed item/seed bootstrap intervals]; 2,000 draws. Native and neutral
observations, and condition contrasts, share the resampled seeds/items. No hidden
vectors are averaged across networks. Preference means strict raw margin >0,
not accuracy or a fitted human-choice probability. There were no ties.

| Condition | Native argument-2 preference | Mean-neutral preference | Fraction of choices changed |
| --- | --- | --- | --- |
| Released | .7969 [.6125, .9563] | .9656 [.9187, .9938] | .1688 [.0312, .3281] |
| Reconstructed original | .7875 [.7063, .8656] | .9719 [.9375, .9969] | .1844 [.1156, .2625] |
| New human -> human | .2969 [.2031, .3937] | .9437 [.8938, .9812] | .6469 [.5500, .7375] |
| V2 -> human | .3781 [.2313, .5281] | .9219 [.8655, .9688] | .5437 [.4031, .6844] |
| Calibrated fixed-B V4 -> human | .3594 [.2344, .4875] | .8781 [.8063, .9375] | .5188 [.3781, .6500] |
| Random -> human | .4750 [.3500, .5969] | .8844 [.8219, .9437] | .4156 [.3124, .5250] |

The released and reconstructed conditions share the same original pretrained
semantic table, so their four seeds reflect downstream variability. New conditions
also include variability from independently trained semantic encoders. All seed
results are retained; none were selected for recovery.

## Margin Decomposition

Each model uses its own mean `mu` over the 293 real 64-dimensional embeddings,
excluding the stored zero-padding row. Only singleton context inference changes:

```text
native singleton input  = (h(a) + 0) / 2
neutral singleton input = (h(a) + mu) / 2
unchanged pair input   = (h(a) + h(b)) / 2

native_margin = score(native singleton) - score(pair)
neutral_margin = score(neutral singleton) - score(pair)
mean_shift_component = native_margin - neutral_margin
```

The decomposition holds exactly in the saved float64 margin arithmetic for all
1,920 seed/item predictions. The component below is generally negative: native
zero padding suppresses singleton scores relative to this neutral counterfactual.

| Condition | Native margin | Neutral margin | Mean-shift component |
| --- | --- | --- | --- |
| Released | 1.0209 [.4968, 1.4489] | 2.3830 [2.0637, 2.6946] | -1.3621 [-1.7431, -1.0361] |
| Reconstructed original | 1.1231 [.7693, 1.4956] | 2.3606 [2.0577, 2.6607] | -1.2376 [-1.5508, -.8789] |
| New human -> human | -1.0531 [-1.4315, -.6901] | 2.7058 [2.2539, 3.1006] | -3.7589 [-4.0543, -3.4984] |
| V2 -> human | -.5565 [-1.0086, -.0783] | 2.4399 [2.0580, 2.7977] | -2.9964 [-3.2535, -2.6568] |
| Calibrated fixed-B V4 -> human | -.8354 [-1.3194, -.3689] | 2.1455 [1.7533, 2.5105] | -2.9810 [-3.2849, -2.6545] |
| Random -> human | -.0910 [-.5078, .2975] | 1.4407 [1.1901, 1.6785] | -1.5317 [-1.7902, -1.2768] |

For the new human model, the negative native mean is therefore not a negative
mean residual-content margin: **2.7058 - 3.7589 = -1.0531**. For released models,
**2.3830 - 1.3621 = 1.0209**. The penalty along this intervention path is much
stronger for new human models. A common output offset would not alter argument
rankings; this intervention instead changes only singleton inputs before the
context and integration nonlinearities.

### Released Minus New Human

| Contrast | Mean | Paired 95% interval |
| --- | ---: | --- |
| Native preference gap | .5000 | [.3031, .6720] |
| Neutral preference gap | .0219 | [-.0281, .0719] |
| Preference-gap change, neutral minus native | -.4781 | [-.6438, -.2875] |
| Native raw-margin gap | 2.0739 | [1.4453, 2.6555] |
| Neutral raw-margin gap | -.3228 | [-.7190, .0779] |
| Raw-margin-gap change | -2.3968 | [-2.8720, -1.9213] |

There is no large remaining mean preference gap in this comparison. Individual
items and the learned representations still differ; a small aggregate gap and
an interval including zero do not prove equivalence or identical content use.

## Context, Gates and the Separate Probe

New-human singleton context L2 change is 9.9086 [9.7559, 10.1085], versus released
7.9096 [7.8197, 7.9733]. Dependent-representation changes are 6.6981 [6.3218, 7.0742]
versus 5.3911 [4.6180, 6.3902]. Context ReLU gate-switch fractions are .0634
[.0580, .0692] versus .0740 [.0662, .0823]; dependent gate-switch fractions are
.0826 [.0592, .1043] versus .0851 [.0782, .0921]. The detailed report provides
these intervals for every condition. These are within-model scalar distances
and gate rates, not aligned-unit comparisons.

The nonhuman probe uses all 293 singleton and 1,024 pair supports and all 293 real
queries, excluding in-support queries from summaries. It has no invented argument
pairs or argument-2 preference statistic. Probe intervals resample seeds and
singleton/pair support rows separately, holding the query population fixed.

| Condition | Native singleton-minus-pair mean logit | Neutral singleton-minus-pair mean logit |
| --- | --- | --- |
| Released | -.6618 [-.8873, -.4808] | 1.5901 [1.4481, 1.7467] |
| New human -> human | -1.3760 [-1.4910, -1.2562] | 2.1467 [2.0036, 2.2853] |
| Random -> human | -.2858 [-.4787, -.1208] | 1.4688 [1.3816, 1.5572] |

Thus the intervention does not simply bring a generic count effect to zero;
it reverses it into a positive singleton advantage on the separate probe. This
helps explain why high argument-2 preference after intervention, including .8844
for random-feature hubs, cannot establish selective human-like reasoning.

Removing the common mean also does not remove every possible support-count cue.
Writing `h(a)=mu+r(a)`, neutral singleton residuals contain `r(a)/2`, whereas pairs
contain `(r(a)+r(b))/2`. Their distributions and variances need not match, and
ReLU nonlinearities can respond to those differences. The remaining margins
combine residual content, query-dependent integration and such distributional
effects. They cannot be assigned exclusively to a pure content mechanism.

## What This Establishes

The native reversal is highly sensitive to the interaction between zero padding
and the semantic-embedding mean in the learned context pathway. Unlike the earlier
global output-intercept diagnostic, this input intervention acts through the
nonlinear gates and almost eliminates the aggregate released/new-human preference
gap. That revises the proximal explanation: a large failure to favor argument 2
does not, by itself, show that new hubs lack the needed residual semantic content.

It does not identify which historical pretraining change produced the sensitivity,
separate the encoder from its jointly learned downstream use, or assign a unique
causal percentage to the mean shift. It does not validate mean-neutral padding
as a replacement training/evaluation protocol. No architecture recommendation,
behavioral tuning, new labels or additional experiment follows automatically.

## Files and Reproduction

- [Detailed numerical report](../../ISC-CI_LLM_validation/reports/semantic_retraining_mean_neutral_padding_20261103/MEAN_NEUTRAL_PADDING_RESULTS.md).
- [Per-condition means and intervals](../../ISC-CI_LLM_validation/reports/semantic_retraining_mean_neutral_padding_20261103/source_data/condition_summary_with_intervals.csv).
- [All item-level predictions](../../ISC-CI_LLM_validation/artifacts/semantic_retraining_mean_neutral_padding_20261103/item_predictions.csv).
- [Native/neutral comparison figure](../../ISC-CI_LLM_validation/reports/semantic_retraining_mean_neutral_padding_20261103/figures/figure_1_native_neutral_comparison.pdf).
- [Margin-decomposition figure](../../ISC-CI_LLM_validation/reports/semantic_retraining_mean_neutral_padding_20261103/figures/figure_2_margin_decomposition.pdf).

Both figures are also available as SVG and 300-dpi PNG. Numeric within-model traces
and model-specific means are saved in `per_model/*/item_traces.npz`; every probe
query score and mask is in `per_model/*/probe_traces.npz`. There are 31,608 saved
probe support/seed rows plus all 1,920 human-task seed/item rows.

```bash
python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py
python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py --report-only
python -m pytest -q ISC-CI_LLM_validation/tests/test_mean_neutral_padding.py
```

Completed runs are hash-checked and reused; the command does not retrain anything.
Native scores exactly match the original scoring function (maximum error 0).
Saved-text native-margin parity has maximum error 3.6208e-7; native choices all
match. Pair scores/contexts, query embeddings, all weights, all 24 checkpoint
hashes and 4,334 prior artifact files were unchanged. Decomposition error is 0.
All **251** validation tests passed; the 10 focused intervention tests passed
after recorded RED -> GREEN steps and batch-rounding refactoring.
