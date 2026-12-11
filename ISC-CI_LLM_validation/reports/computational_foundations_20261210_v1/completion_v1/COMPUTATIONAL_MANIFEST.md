# Completed Computational Manifest

52 primary alternative CI400 fits:32 replicated PCA/SVD,8 single-seed RP/identity,12 targeted PCA+B1; plus12 targeted matched-preprocessing sensitivity fits (human-unified ISC/PCA/SVD, four seeds). Exact native references were reused. Every fit has409600episodes and four-seed comparisons use seeds0..3. Raw input is a separate resource-gated supplementary pilot, with outcome in raw_pilot/complete.json.

| Fit | Seed | Trainable Parameters | Input Width |
|---|---:|---:|---:|
| human_original_PCA64_seed0 | 0 | 75205 |64|
| human_original_PCA64_seed1 | 1 | 75205 |64|
| human_original_PCA64_seed2 | 2 | 75205 |64|
| human_original_PCA64_seed3 | 3 | 75205 |64|
| human_original_SVD64_seed0 | 0 | 75205 |64|
| human_original_SVD64_seed1 | 1 | 75205 |64|
| human_original_SVD64_seed2 | 2 | 75205 |64|
| human_original_SVD64_seed3 | 3 | 75205 |64|
| human_original_RP64_seed0 | 0 | 75205 |64|
| human_original_IDENTITY64_seed0 | 0 | 75205 |64|
| human_unified_PCA64_seed0 | 0 | 214654 |64|
| human_unified_PCA64_seed1 | 1 | 214654 |64|
| human_unified_PCA64_seed2 | 2 | 214654 |64|
| human_unified_PCA64_seed3 | 3 | 214654 |64|
| human_unified_SVD64_seed0 | 0 | 214654 |64|
| human_unified_SVD64_seed1 | 1 | 214654 |64|
| human_unified_SVD64_seed2 | 2 | 214654 |64|
| human_unified_SVD64_seed3 | 3 | 214654 |64|
| human_unified_RP64_seed0 | 0 | 214654 |64|
| human_unified_IDENTITY64_seed0 | 0 | 214654 |64|
| v6_PCA64_seed0 | 0 | 518062 |64|
| v6_PCA64_seed1 | 1 | 518062 |64|
| v6_PCA64_seed2 | 2 | 518062 |64|
| v6_PCA64_seed3 | 3 | 518062 |64|
| v6_SVD64_seed0 | 0 | 518062 |64|
| v6_SVD64_seed1 | 1 | 518062 |64|
| v6_SVD64_seed2 | 2 | 518062 |64|
| v6_SVD64_seed3 | 3 | 518062 |64|
| v6_RP64_seed0 | 0 | 518062 |64|
| v6_IDENTITY64_seed0 | 0 | 518062 |64|
| nova_PCA64_seed0 | 0 | 661768 |64|
| nova_PCA64_seed1 | 1 | 661768 |64|
| nova_PCA64_seed2 | 2 | 661768 |64|
| nova_PCA64_seed3 | 3 | 661768 |64|
| nova_SVD64_seed0 | 0 | 661768 |64|
| nova_SVD64_seed1 | 1 | 661768 |64|
| nova_SVD64_seed2 | 2 | 661768 |64|
| nova_SVD64_seed3 | 3 | 661768 |64|
| nova_RP64_seed0 | 0 | 661768 |64|
| nova_IDENTITY64_seed0 | 0 | 661768 |64|
| v6_B1draw0_PCA64_seed0 | 0 | 518062 |64|
| v6_B1draw0_PCA64_seed1 | 1 | 518062 |64|
| v6_B1draw0_PCA64_seed2 | 2 | 518062 |64|
| v6_B1draw0_PCA64_seed3 | 3 | 518062 |64|
| v6_B1draw1_PCA64_seed0 | 0 | 518062 |64|
| v6_B1draw1_PCA64_seed1 | 1 | 518062 |64|
| v6_B1draw1_PCA64_seed2 | 2 | 518062 |64|
| v6_B1draw1_PCA64_seed3 | 3 | 518062 |64|
| v6_B1draw2_PCA64_seed0 | 0 | 518062 |64|
| v6_B1draw2_PCA64_seed1 | 1 | 518062 |64|
| v6_B1draw2_PCA64_seed2 | 2 | 518062 |64|
| v6_B1draw2_PCA64_seed3 | 3 | 518062 |64|
| human_unified_Z_ISC64_seed0 | 0 | 214654 |64|
| human_unified_Z_ISC64_seed1 | 1 | 214654 |64|
| human_unified_Z_ISC64_seed2 | 2 | 214654 |64|
| human_unified_Z_ISC64_seed3 | 3 | 214654 |64|
| human_unified_Z_PCA64_seed0 | 0 | 214654 |64|
| human_unified_Z_PCA64_seed1 | 1 | 214654 |64|
| human_unified_Z_PCA64_seed2 | 2 | 214654 |64|
| human_unified_Z_PCA64_seed3 | 3 | 214654 |64|
| human_unified_Z_SVD64_seed0 | 0 | 214654 |64|
| human_unified_Z_SVD64_seed1 | 1 | 214654 |64|
| human_unified_Z_SVD64_seed2 | 2 | 214654 |64|
| human_unified_Z_SVD64_seed3 | 3 | 214654 |64|
| human_unified_RAW (supplementary) |0|848766|2541|

See the frozen training manifest, actual signed-input profile and raw_pilot/design.json for source hashes, computational estimates and raw width/capacity controls. Final validation is separate; training completion alone is not the scientific completion gate.
