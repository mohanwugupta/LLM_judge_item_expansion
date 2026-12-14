# Functional Semantic Control

Reference 1cf236d8f3b02710b29d891a09b840e0de352468. [Frozen configuration](../../configs/functional_predictive_foundations.json). Historical artifacts unchanged; four paired neural seeds are not four environments. No paid calls, new labels, human responses or encoder/context training.

New heads compare the same frozen64D inputs, object/task splits and targets within each environment. Full pretraining provenance is the 350-object human dataset (2,541 semantic + 355 auxiliary outputs) and the 277-object V6 dataset; the 228 downstream objects do not replace Stage 1. Tasks 0--32 are semantic, 33 is size, 34 is category, and 35 is identity. No original unnamed-task dictionary is invented.

[Control summary](A/control_summary.csv); [paired uncertainty](A/paired_control_contrasts.csv); [native-system availability](../../artifacts/functional_predictive_foundations_v1/A/native_systems/availability.csv).

| environment   | condition   |   difference |     ci_low |    ci_high |    holm_p |
|:--------------|:------------|-------------:|-----------:|-----------:|----------:|
| human_unified | R3_joint    |  -0.00550031 | -0.0270387 |  0.0169134 | 1         |
| human_unified | R3w_matched |   0.0134594  | -0.0113962 |  0.0402645 | 1         |
| human_unified | R5_PCA64    |  -0.112052   | -0.142096  | -0.0877378 | 0.0049975 |
| human_unified | R6_SVD64    |  -0.113867   | -0.142257  | -0.0888232 | 0.0049975 |
| human_unified | R7_RP64     |   0.0037914  | -0.0254481 |  0.0380212 | 1         |
| v6            | R3_joint    |  -0.00181903 | -0.0155045 |  0.0151719 | 1         |
| v6            | R3w_matched |   0.00156774 | -0.0153861 |  0.021504  | 1         |
| v6            | R5_PCA64    |  -0.11282    | -0.137767  | -0.0830492 | 0.0049975 |
| v6            | R6_SVD64    |  -0.112478   | -0.13639   | -0.0819942 | 0.0049975 |
| v6            | R7_RP64     |  -0.00234688 | -0.0243162 |  0.0193185 | 1         |

Lower balanced-Brier differences favor the alternative. A tradeoff requires recovery and control effects in opposite directions; poor recovery alone does not establish specialization. Direct heads receive explicit task masking; their zero irrelevant activation is engineered, not learned suppression. R3 has no trained task path and R3w native outputs target expected task frequencies; DesignA is not the primary matched binary retrieval comparison. See zero/oracle, unconditional, competition and practiced/heldout tables in A. Existing property-excluded and CI400 behavioral evidence is linked as reused evidence, not new human confirmation. The original ISC control-learning curves, human interference profiles, reliability and size/kind geometry are retained in A/reused_original_ISC_* with their SCOPE_RECOVERY notes. Those are historical native-system results, not newly fitted PCA/R3 control-learning replications. Genuinely new task definitions and unseen concepts are unavailable under this fixed one-hot vocabulary.

NOVA gate: {"gate": "R3 versus R0 >=.01 lower heldout semantic balanced Brier, paired CI excludes0 in BOTH primary environments", "maximum_new_control_fits": 32, "outcome_selection_uses_human": false, "status": "not_triggered", "triggered": false}
