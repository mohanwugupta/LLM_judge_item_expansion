# Previous Results Synthesis

Question: what computational gap remains after environmental controls?

On common228 with identical full-human350 encoders, original versus unified
contexts yields neural macro similarity r=.5412 versus .5396, not the historical
large deficit. Exact inference improves from .5141 to .6536. The question is why
learned inference fails to exploit that additional information, not how to repair
a reliably reproduced large neural similarity deficit. Dataset-level changes are
heterogeneous and these macro averages are descriptive, not aggregate tests.

B1/B2 both reduce prediction despite preserving margins; category prevalence alone
does not restore actual structure. These interventions do not preserve all
category-conditioned covariance. Cross-category enrichment appears to benefit
similarity more than induction; source replication remains necessary. The four-cell
pattern motivates, but does not establish, compensation: direct AA-RA-AR+RR tests
are required. A valid encoder gives native CI information unavailable to context-only
Bayes, so that gap is not a fair comparison of computation alone.

Existing safe_correlation returns NaN for constant/undersized datasets; existing
weighted statistics also leave undefined correlations missing. The attached
Osherson audit reports all undefined estimates rather than replacing them by0.
The new factorial estimator centers predictions before weighted covariance; a
synthetic nearly-constant test exposed catastrophic cancellation in the uncentered
moment formula. Historical tables are not altered. New factorial contrasts require
every four-cell statistic to be defined, preventing
asymmetric available-seed averaging. Historical tables remain unchanged.

Compression controls, matched readouts and hybrid context probabilities address
different uncertainties: information accessibility, explicit label identification,
and downstream application. None alone identifies a unique causal mechanism.
