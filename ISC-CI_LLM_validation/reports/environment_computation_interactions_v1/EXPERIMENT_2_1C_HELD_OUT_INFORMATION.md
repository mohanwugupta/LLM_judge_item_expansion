# Experiment 2.1C: Held-Out Information

9728 OOF feature/seed/draw/decoder scores concern excluded properties; 1216 concern properties already seen by frozen representations. These are different scientific questions and are never pooled as held-out generalization.

144/144 observed contrasts are defined; 144 have finite intervals and 111 intervals exclude zero before multiplicity correction. Holm-adjusted p-values are defined for 144 tests; 79 are below .05. These counts summarize the registered family, not independent discoveries or unique causal mechanisms.

## Accessibility and Generalization

| scope | environment | representation | decoder | balanced_brier | brier | feature_seed_draw_scores | defined_balanced_scores |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | human_unified | ISC64 | linear | 0.165163 | 0.0518537 | 32 | 32 |
| frozen | human_unified | ISC64 | logistic | 0.172406 | 0.0392984 | 32 | 32 |
| frozen | human_unified | ISC64 | nonlinear | 0.145441 | 0.0313727 | 32 | 32 |
| frozen | human_unified | PCA64 | linear | 0.0943345 | 0.0195864 | 32 | 32 |
| frozen | human_unified | PCA64 | logistic | 0.128501 | 0.0202837 | 32 | 32 |
| frozen | human_unified | PCA64 | nonlinear | 0.125246 | 0.0216941 | 32 | 32 |
| frozen | human_unified | PCA64_matched | linear | 0.0950668 | 0.0199019 | 32 | 32 |
| frozen | human_unified | PCA64_matched | logistic | 0.131608 | 0.0207266 | 32 | 32 |
| frozen | human_unified | PCA64_matched | nonlinear | 0.125629 | 0.0214009 | 32 | 32 |
| frozen | human_unified | PREVALENCE | prevalence | 0.374331 | 0.130819 | 32 | 32 |
| frozen | human_unified | RP64 | linear | 0.142809 | 0.0431866 | 32 | 32 |
| frozen | human_unified | RP64 | logistic | 0.155297 | 0.0373976 | 32 | 32 |
| frozen | human_unified | RP64 | nonlinear | 0.145404 | 0.0381588 | 32 | 32 |
| frozen | human_unified | RP64_matched | linear | 0.142319 | 0.0432231 | 32 | 32 |
| frozen | human_unified | RP64_matched | logistic | 0.154483 | 0.0367209 | 32 | 32 |
| frozen | human_unified | RP64_matched | nonlinear | 0.146309 | 0.037996 | 32 | 32 |
| frozen | human_unified | SVD64 | linear | 0.0941244 | 0.0194112 | 32 | 32 |
| frozen | human_unified | SVD64 | logistic | 0.130104 | 0.0203237 | 32 | 32 |
| frozen | human_unified | SVD64 | nonlinear | 0.125834 | 0.0214767 | 32 | 32 |
| frozen | v6 | ISC64 | linear | 0.198224 | 0.0671559 | 32 | 32 |
| frozen | v6 | ISC64 | logistic | 0.23771 | 0.0589254 | 32 | 32 |
| frozen | v6 | ISC64 | nonlinear | 0.203493 | 0.0563749 | 32 | 32 |
| frozen | v6 | PCA64 | linear | 0.127828 | 0.0401273 | 32 | 32 |
| frozen | v6 | PCA64 | logistic | 0.124727 | 0.0395933 | 32 | 32 |
| frozen | v6 | PCA64 | nonlinear | 0.157633 | 0.0404767 | 32 | 32 |
| frozen | v6 | PCA64_matched | linear | 0.127385 | 0.0401234 | 32 | 32 |
| frozen | v6 | PCA64_matched | logistic | 0.124068 | 0.0394358 | 32 | 32 |
| frozen | v6 | PCA64_matched | nonlinear | 0.156885 | 0.0403633 | 32 | 32 |
| frozen | v6 | PREVALENCE | prevalence | 0.386305 | 0.117444 | 32 | 32 |
| frozen | v6 | RP64 | linear | 0.20807 | 0.0717985 | 32 | 32 |
| frozen | v6 | RP64 | logistic | 0.234298 | 0.066354 | 32 | 32 |
| frozen | v6 | RP64 | nonlinear | 0.217813 | 0.0650041 | 32 | 32 |
| frozen | v6 | RP64_matched | linear | 0.207427 | 0.0717177 | 32 | 32 |
| frozen | v6 | RP64_matched | logistic | 0.23316 | 0.0653947 | 32 | 32 |
| frozen | v6 | RP64_matched | nonlinear | 0.217477 | 0.0657512 | 32 | 32 |
| frozen | v6 | SVD64 | linear | 0.129327 | 0.0402005 | 32 | 32 |
| frozen | v6 | SVD64 | logistic | 0.12892 | 0.0409166 | 32 | 32 |
| frozen | v6 | SVD64 | nonlinear | 0.158936 | 0.0407544 | 32 | 32 |
| heldout | human_unified | ISC64 | linear | 0.167817 | 0.0475213 | 256 | 256 |
| heldout | human_unified | ISC64 | logistic | 0.16516 | 0.0360178 | 256 | 256 |
| heldout | human_unified | ISC64 | nonlinear | 0.158801 | 0.0354765 | 256 | 256 |
| heldout | human_unified | PCA64 | linear | 0.0988083 | 0.0246686 | 256 | 256 |
| heldout | human_unified | PCA64 | logistic | 0.12154 | 0.0263476 | 256 | 256 |
| heldout | human_unified | PCA64 | nonlinear | 0.12026 | 0.0255824 | 256 | 256 |
| heldout | human_unified | PCA64_matched | linear | 0.0980776 | 0.0247395 | 256 | 256 |
| heldout | human_unified | PCA64_matched | logistic | 0.120595 | 0.0264042 | 256 | 256 |
| heldout | human_unified | PCA64_matched | nonlinear | 0.124108 | 0.0258629 | 256 | 256 |
| heldout | human_unified | PREVALENCE | prevalence | 0.412045 | 0.0925502 | 256 | 256 |
| heldout | human_unified | RP64 | linear | 0.126819 | 0.0349244 | 256 | 256 |
| heldout | human_unified | RP64 | logistic | 0.131593 | 0.0296902 | 256 | 256 |
| heldout | human_unified | RP64 | nonlinear | 0.137835 | 0.0314737 | 256 | 256 |
| heldout | human_unified | RP64_matched | linear | 0.126548 | 0.0347612 | 256 | 256 |
| heldout | human_unified | RP64_matched | logistic | 0.131803 | 0.0297128 | 256 | 256 |
| heldout | human_unified | RP64_matched | nonlinear | 0.138493 | 0.0313636 | 256 | 256 |
| heldout | human_unified | SVD64 | linear | 0.0983665 | 0.0246568 | 256 | 256 |
| heldout | human_unified | SVD64 | logistic | 0.120728 | 0.026665 | 256 | 256 |
| heldout | human_unified | SVD64 | nonlinear | 0.12125 | 0.0258855 | 256 | 256 |
| heldout | v6 | ISC64 | linear | 0.236529 | 0.0474739 | 256 | 256 |
| heldout | v6 | ISC64 | logistic | 0.271121 | 0.0392675 | 256 | 256 |
| heldout | v6 | ISC64 | nonlinear | 0.241287 | 0.0392367 | 256 | 256 |
| heldout | v6 | PCA64 | linear | 0.130225 | 0.0250111 | 256 | 256 |
| heldout | v6 | PCA64 | logistic | 0.160978 | 0.0271672 | 256 | 256 |
| heldout | v6 | PCA64 | nonlinear | 0.160491 | 0.0253087 | 256 | 256 |
| heldout | v6 | PCA64_matched | linear | 0.130092 | 0.0249747 | 256 | 256 |
| heldout | v6 | PCA64_matched | logistic | 0.161037 | 0.027117 | 256 | 256 |
| heldout | v6 | PCA64_matched | nonlinear | 0.160459 | 0.0253369 | 256 | 256 |
| heldout | v6 | PREVALENCE | prevalence | 0.434798 | 0.0691095 | 256 | 256 |
| heldout | v6 | RP64 | linear | 0.202581 | 0.0409817 | 256 | 256 |
| heldout | v6 | RP64 | logistic | 0.220717 | 0.0345636 | 256 | 256 |
| heldout | v6 | RP64 | nonlinear | 0.21662 | 0.0353816 | 256 | 256 |
| heldout | v6 | RP64_matched | linear | 0.20248 | 0.0409622 | 256 | 256 |
| heldout | v6 | RP64_matched | logistic | 0.220286 | 0.0344858 | 256 | 256 |
| heldout | v6 | RP64_matched | nonlinear | 0.21615 | 0.0352852 | 256 | 256 |
| heldout | v6 | SVD64 | linear | 0.131993 | 0.0250889 | 256 | 256 |
| heldout | v6 | SVD64 | logistic | 0.164941 | 0.0269458 | 256 | 256 |
| heldout | v6 | SVD64 | nonlinear | 0.161165 | 0.0253586 | 256 | 256 |
| trajectory | human_unified | ISC64_epoch030 | linear | 0.164807 | 0.0517202 | 32 | 32 |
| trajectory | human_unified | ISC64_epoch030 | logistic | 0.168954 | 0.0388165 | 32 | 32 |
| trajectory | human_unified | ISC64_epoch030 | nonlinear | 0.145452 | 0.0314632 | 32 | 32 |
| trajectory | human_unified | ISC64_epoch040 | linear | 0.165163 | 0.0518537 | 32 | 32 |
| trajectory | human_unified | ISC64_epoch040 | logistic | 0.172406 | 0.0392984 | 32 | 32 |
| trajectory | human_unified | ISC64_epoch040 | nonlinear | 0.145441 | 0.0313727 | 32 | 32 |
| trajectory | human_unified | PREVALENCE | prevalence | 0.374331 | 0.130819 | 32 | 32 |
| trajectory | v6 | ISC64_epoch005 | linear | 0.287383 | 0.0897612 | 32 | 32 |
| trajectory | v6 | ISC64_epoch005 | logistic | 0.32769 | 0.0983897 | 32 | 32 |
| trajectory | v6 | ISC64_epoch005 | nonlinear | 0.346627 | 0.106975 | 32 | 32 |
| trajectory | v6 | ISC64_epoch010 | linear | 0.208888 | 0.0662393 | 32 | 32 |
| trajectory | v6 | ISC64_epoch010 | logistic | 0.226951 | 0.0677143 | 32 | 32 |
| trajectory | v6 | ISC64_epoch010 | nonlinear | 0.224475 | 0.06547 | 32 | 32 |
| trajectory | v6 | ISC64_epoch020 | linear | 0.170539 | 0.0633459 | 32 | 32 |
| trajectory | v6 | ISC64_epoch020 | logistic | 0.18223 | 0.0561889 | 32 | 32 |
| trajectory | v6 | ISC64_epoch020 | nonlinear | 0.186929 | 0.0543401 | 32 | 32 |
| trajectory | v6 | ISC64_epoch030 | linear | 0.196857 | 0.067737 | 32 | 32 |
| trajectory | v6 | ISC64_epoch030 | logistic | 0.231373 | 0.0594278 | 32 | 32 |
| trajectory | v6 | ISC64_epoch030 | nonlinear | 0.20382 | 0.0575954 | 32 | 32 |
| trajectory | v6 | ISC64_epoch040 | linear | 0.198224 | 0.0671559 | 32 | 32 |
| trajectory | v6 | ISC64_epoch040 | logistic | 0.23771 | 0.0589254 | 32 | 32 |
| trajectory | v6 | ISC64_epoch040 | nonlinear | 0.203493 | 0.0563749 | 32 | 32 |
| trajectory | v6 | PREVALENCE | prevalence | 0.386305 | 0.117444 | 32 | 32 |

Means are descriptive macro error summaries, not independent feature tests. B/paired_contrasts.csv supplies hierarchical object/feature-draw/seed inference. Failed nonlinear decoding does not establish information absence or a converged decoder. Object-disjoint decoder transfer does not mean that ISC encoded previously unseen concepts. Native supervised-CI query diagnostics use their separate original inventory.

## Validated Workstream Findings

# Held-Out Information Results

Completed 144/144 jobs; 64/64 native ISC40 fits.
Pending jobs remain pending, not scientific feasibility stops. No CI retraining is performed.

## Numerical Findings
- frozen / human_unified / ISC64 / linear: mean feature Brier 0.051854; balanced Brier 0.165163; 32 feature/seed/draw scores.
- frozen / human_unified / ISC64 / logistic: mean feature Brier 0.039298; balanced Brier 0.172406; 32 feature/seed/draw scores.
- frozen / human_unified / ISC64 / nonlinear: mean feature Brier 0.031373; balanced Brier 0.145441; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64 / linear: mean feature Brier 0.019586; balanced Brier 0.094335; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64 / logistic: mean feature Brier 0.020284; balanced Brier 0.128501; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64 / nonlinear: mean feature Brier 0.021694; balanced Brier 0.125246; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64_matched / linear: mean feature Brier 0.019902; balanced Brier 0.095067; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64_matched / logistic: mean feature Brier 0.020727; balanced Brier 0.131608; 32 feature/seed/draw scores.
- frozen / human_unified / PCA64_matched / nonlinear: mean feature Brier 0.021401; balanced Brier 0.125629; 32 feature/seed/draw scores.
- frozen / human_unified / RP64 / linear: mean feature Brier 0.043187; balanced Brier 0.142809; 32 feature/seed/draw scores.
- frozen / human_unified / RP64 / logistic: mean feature Brier 0.037398; balanced Brier 0.155297; 32 feature/seed/draw scores.
- frozen / human_unified / RP64 / nonlinear: mean feature Brier 0.038159; balanced Brier 0.145404; 32 feature/seed/draw scores.
- frozen / human_unified / RP64_matched / linear: mean feature Brier 0.043223; balanced Brier 0.142319; 32 feature/seed/draw scores.
- frozen / human_unified / RP64_matched / logistic: mean feature Brier 0.036721; balanced Brier 0.154483; 32 feature/seed/draw scores.
- frozen / human_unified / RP64_matched / nonlinear: mean feature Brier 0.037996; balanced Brier 0.146309; 32 feature/seed/draw scores.
- frozen / human_unified / SVD64 / linear: mean feature Brier 0.019411; balanced Brier 0.094124; 32 feature/seed/draw scores.
- frozen / human_unified / SVD64 / logistic: mean feature Brier 0.020324; balanced Brier 0.130104; 32 feature/seed/draw scores.
- frozen / human_unified / SVD64 / nonlinear: mean feature Brier 0.021477; balanced Brier 0.125834; 32 feature/seed/draw scores.
- frozen / v6 / ISC64 / linear: mean feature Brier 0.067156; balanced Brier 0.198224; 32 feature/seed/draw scores.
- frozen / v6 / ISC64 / logistic: mean feature Brier 0.058925; balanced Brier 0.237710; 32 feature/seed/draw scores.
- frozen / v6 / ISC64 / nonlinear: mean feature Brier 0.056375; balanced Brier 0.203493; 32 feature/seed/draw scores.
- frozen / v6 / PCA64 / linear: mean feature Brier 0.040127; balanced Brier 0.127828; 32 feature/seed/draw scores.
- frozen / v6 / PCA64 / logistic: mean feature Brier 0.039593; balanced Brier 0.124727; 32 feature/seed/draw scores.
- frozen / v6 / PCA64 / nonlinear: mean feature Brier 0.040477; balanced Brier 0.157633; 32 feature/seed/draw scores.
- frozen / v6 / PCA64_matched / linear: mean feature Brier 0.040123; balanced Brier 0.127385; 32 feature/seed/draw scores.
- frozen / v6 / PCA64_matched / logistic: mean feature Brier 0.039436; balanced Brier 0.124068; 32 feature/seed/draw scores.
- frozen / v6 / PCA64_matched / nonlinear: mean feature Brier 0.040363; balanced Brier 0.156885; 32 feature/seed/draw scores.
- frozen / v6 / RP64 / linear: mean feature Brier 0.071799; balanced Brier 0.208070; 32 feature/seed/draw scores.
- frozen / v6 / RP64 / logistic: mean feature Brier 0.066354; balanced Brier 0.234298; 32 feature/seed/draw scores.
- frozen / v6 / RP64 / nonlinear: mean feature Brier 0.065004; balanced Brier 0.217813; 32 feature/seed/draw scores.
- frozen / v6 / RP64_matched / linear: mean feature Brier 0.071718; balanced Brier 0.207427; 32 feature/seed/draw scores.
- frozen / v6 / RP64_matched / logistic: mean feature Brier 0.065395; balanced Brier 0.233160; 32 feature/seed/draw scores.
- frozen / v6 / RP64_matched / nonlinear: mean feature Brier 0.065751; balanced Brier 0.217477; 32 feature/seed/draw scores.
- frozen / v6 / SVD64 / linear: mean feature Brier 0.040201; balanced Brier 0.129327; 32 feature/seed/draw scores.
- frozen / v6 / SVD64 / logistic: mean feature Brier 0.040917; balanced Brier 0.128920; 32 feature/seed/draw scores.
- frozen / v6 / SVD64 / nonlinear: mean feature Brier 0.040754; balanced Brier 0.158936; 32 feature/seed/draw scores.
- heldout / human_unified / ISC64 / linear: mean feature Brier 0.047521; balanced Brier 0.167817; 256 feature/seed/draw scores.
- heldout / human_unified / ISC64 / logistic: mean feature Brier 0.036018; balanced Brier 0.165160; 256 feature/seed/draw scores.
- heldout / human_unified / ISC64 / nonlinear: mean feature Brier 0.035477; balanced Brier 0.158801; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64 / linear: mean feature Brier 0.024669; balanced Brier 0.098808; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64 / logistic: mean feature Brier 0.026348; balanced Brier 0.121540; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64 / nonlinear: mean feature Brier 0.025582; balanced Brier 0.120260; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64_matched / linear: mean feature Brier 0.024739; balanced Brier 0.098078; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64_matched / logistic: mean feature Brier 0.026404; balanced Brier 0.120595; 256 feature/seed/draw scores.
- heldout / human_unified / PCA64_matched / nonlinear: mean feature Brier 0.025863; balanced Brier 0.124108; 256 feature/seed/draw scores.
- heldout / human_unified / RP64 / linear: mean feature Brier 0.034924; balanced Brier 0.126819; 256 feature/seed/draw scores.
- heldout / human_unified / RP64 / logistic: mean feature Brier 0.029690; balanced Brier 0.131593; 256 feature/seed/draw scores.
- heldout / human_unified / RP64 / nonlinear: mean feature Brier 0.031474; balanced Brier 0.137835; 256 feature/seed/draw scores.
- heldout / human_unified / RP64_matched / linear: mean feature Brier 0.034761; balanced Brier 0.126548; 256 feature/seed/draw scores.
- heldout / human_unified / RP64_matched / logistic: mean feature Brier 0.029713; balanced Brier 0.131803; 256 feature/seed/draw scores.
- heldout / human_unified / RP64_matched / nonlinear: mean feature Brier 0.031364; balanced Brier 0.138493; 256 feature/seed/draw scores.
- heldout / human_unified / SVD64 / linear: mean feature Brier 0.024657; balanced Brier 0.098366; 256 feature/seed/draw scores.
- heldout / human_unified / SVD64 / logistic: mean feature Brier 0.026665; balanced Brier 0.120728; 256 feature/seed/draw scores.
- heldout / human_unified / SVD64 / nonlinear: mean feature Brier 0.025886; balanced Brier 0.121250; 256 feature/seed/draw scores.
- heldout / v6 / ISC64 / linear: mean feature Brier 0.047474; balanced Brier 0.236529; 256 feature/seed/draw scores.
- heldout / v6 / ISC64 / logistic: mean feature Brier 0.039267; balanced Brier 0.271121; 256 feature/seed/draw scores.
- heldout / v6 / ISC64 / nonlinear: mean feature Brier 0.039237; balanced Brier 0.241287; 256 feature/seed/draw scores.
- heldout / v6 / PCA64 / linear: mean feature Brier 0.025011; balanced Brier 0.130225; 256 feature/seed/draw scores.
- heldout / v6 / PCA64 / logistic: mean feature Brier 0.027167; balanced Brier 0.160978; 256 feature/seed/draw scores.
- heldout / v6 / PCA64 / nonlinear: mean feature Brier 0.025309; balanced Brier 0.160491; 256 feature/seed/draw scores.
- heldout / v6 / PCA64_matched / linear: mean feature Brier 0.024975; balanced Brier 0.130092; 256 feature/seed/draw scores.
- heldout / v6 / PCA64_matched / logistic: mean feature Brier 0.027117; balanced Brier 0.161037; 256 feature/seed/draw scores.
- heldout / v6 / PCA64_matched / nonlinear: mean feature Brier 0.025337; balanced Brier 0.160459; 256 feature/seed/draw scores.
- heldout / v6 / RP64 / linear: mean feature Brier 0.040982; balanced Brier 0.202581; 256 feature/seed/draw scores.
- heldout / v6 / RP64 / logistic: mean feature Brier 0.034564; balanced Brier 0.220717; 256 feature/seed/draw scores.
- heldout / v6 / RP64 / nonlinear: mean feature Brier 0.035382; balanced Brier 0.216620; 256 feature/seed/draw scores.
- heldout / v6 / RP64_matched / linear: mean feature Brier 0.040962; balanced Brier 0.202480; 256 feature/seed/draw scores.
- heldout / v6 / RP64_matched / logistic: mean feature Brier 0.034486; balanced Brier 0.220286; 256 feature/seed/draw scores.
- heldout / v6 / RP64_matched / nonlinear: mean feature Brier 0.035285; balanced Brier 0.216150; 256 feature/seed/draw scores.
- heldout / v6 / SVD64 / linear: mean feature Brier 0.025089; balanced Brier 0.131993; 256 feature/seed/draw scores.
- heldout / v6 / SVD64 / logistic: mean feature Brier 0.026946; balanced Brier 0.164941; 256 feature/seed/draw scores.
- heldout / v6 / SVD64 / nonlinear: mean feature Brier 0.025359; balanced Brier 0.161165; 256 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch030 / linear: mean feature Brier 0.051720; balanced Brier 0.164807; 32 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch030 / logistic: mean feature Brier 0.038816; balanced Brier 0.168954; 32 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch030 / nonlinear: mean feature Brier 0.031463; balanced Brier 0.145452; 32 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch040 / linear: mean feature Brier 0.051854; balanced Brier 0.165163; 32 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch040 / logistic: mean feature Brier 0.039298; balanced Brier 0.172406; 32 feature/seed/draw scores.
- trajectory / human_unified / ISC64_epoch040 / nonlinear: mean feature Brier 0.031373; balanced Brier 0.145441; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch005 / linear: mean feature Brier 0.089761; balanced Brier 0.287383; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch005 / logistic: mean feature Brier 0.098390; balanced Brier 0.327690; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch005 / nonlinear: mean feature Brier 0.106975; balanced Brier 0.346627; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch010 / linear: mean feature Brier 0.066239; balanced Brier 0.208888; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch010 / logistic: mean feature Brier 0.067714; balanced Brier 0.226951; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch010 / nonlinear: mean feature Brier 0.065470; balanced Brier 0.224475; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch020 / linear: mean feature Brier 0.063346; balanced Brier 0.170539; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch020 / logistic: mean feature Brier 0.056189; balanced Brier 0.182230; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch020 / nonlinear: mean feature Brier 0.054340; balanced Brier 0.186929; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch030 / linear: mean feature Brier 0.067737; balanced Brier 0.196857; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch030 / logistic: mean feature Brier 0.059428; balanced Brier 0.231373; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch030 / nonlinear: mean feature Brier 0.057595; balanced Brier 0.203820; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch040 / linear: mean feature Brier 0.067156; balanced Brier 0.198224; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch040 / logistic: mean feature Brier 0.058925; balanced Brier 0.237710; 32 feature/seed/draw scores.
- trajectory / v6 / ISC64_epoch040 / nonlinear: mean feature Brier 0.056375; balanced Brier 0.203493; 32 feature/seed/draw scores.

Means are descriptive, not independent tests. Paired hierarchical estimates are in paired_contrasts.csv; incomplete replication is labelled exploratory.
Metadata-defined prevalence/task/taxonomic-cross-category/redundancy/information/relevance summaries are in stratified_reconstruction.csv; feature, seed and intervention-draw counts are reported separately.
Decoder diagnostics: 70380 recorded fits; 23460 recorded warnings. See decoder_convergence.csv. Fixed-budget nonlinear fits are convergence-unverified, not evidence against undertraining.

## Limitations
One-hot ISC learns the complete known object inventory. Object-disjoint decoder transfer does not establish encoding of unseen concepts.
Frozen diagnostics saw the target properties; only scope=heldout measures untrained properties. Name-output auxiliaries are masked in target-excluded fits, leaking size/category outputs are masked, and object-task pairs are rebuilt from permitted targets.
Nonlinear decoding uses a small fixed-budget tanh MLP. Poor decoding does not establish information absence; recorded iterations/warnings must be inspected for optimization limitations.
Matched random controls match coherent subsets in prevalence bins, not exact counts or cross-category structure. Cross-category comparisons are stratified/descriptive, not a uniquely selective causal intervention.
Exact-support query application isolates query membership recovery. Historical native CI is reported on its separate original supervised inventory and is not heldout generalization.
Only two independent feature draws are used; seeds are not additional environmental replications. NOVA training is deferred, not scientifically infeasible.


Shared-defined items are primary. Maximum coverage, item identities, original decision/LCA parameters, paired network seeds and independent environmental draws remain distinct. No thresholds were selected on human outcomes. Undefined quantities are not zero effects; nonsignificance is not equivalence.
