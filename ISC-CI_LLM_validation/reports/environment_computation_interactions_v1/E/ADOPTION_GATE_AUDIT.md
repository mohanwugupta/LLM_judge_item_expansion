# Adoption Gate Audit

2924 original common228 items; 18 task/dataset outcomes; 432 prespecified component/outcome/metric checks; 0 eligible components.

Expected outcomes are regenerated from original task definitions with the original item_table scorer, not inferred from Q1 or another available contrast table. Qualitative phenomena without human outcomes remain descriptive, not numerical noninferiority tests. Pearson and original paper statistics are checked for every original dataset. Primary directional paper statistics are retained, never replaced by correlations.

The frozen gates remain: Brier difference <=-.001 and upper95<0; every behavioral lower95>-.05; >=90% shared-defined original items across BOTH mechanisms and ALL four paired seeds. Missing datasets or seeds fail coverage. Maximum available per-model coverage is not substituted for paired coverage. No new matrix draws are invented from network seeds. Paired cluster/seed resampling reuses original statistics and stable correlation moments.

adoption_outcomes.csv lists each dataset, shared denominator, undefined comparison, reliable deterioration (upper95<-.05), noninferiority (lower95>-.05), or insufficient precision. adoption_gates.csv separates computational, behavioral, and coverage failures and lists responsible datasets. adoption_old_vs_new.csv preserves frozen decisions alongside reaudited decisions. Nonsignificance never counts as noninferiority; no criteria were relaxed.
