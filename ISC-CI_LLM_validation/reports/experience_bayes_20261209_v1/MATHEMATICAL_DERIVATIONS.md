# Mathematical Derivations

## Implemented Environment

Let N be the real object count, F the retained context-label count, X the binary
matrix, n_c=sum_i X_ic and pi the normalized context prior (uniform in all actual
checkpoints). Zero columns have zero prior and are not sampled. Requested r is
uniform on {1,2}; t=min(r,n_c). Define a_t(c)=sum_r P(r)1[min(r,n_c)=t]. Thus a_1=1
for singletons, a_1=a_2=1/2 otherwise. Ordered distinct positive supports have

    P(S,c)=pi_c a_t(c) product_{i in S} X_ic / (n_c)_t.

For unordered S multiply by t!; it cancels in posterior normalization. A padded
singleton is observationally a real singleton, not an additional negative support.
No prior normalization over compatible hypotheses is performed until after the
size-dependent likelihood is applied. Duplicate labels retain separate priors.

    Z(S)=sum_c P(S,c); p(c|S)=P(S,c)/Z(S).
    m(q|S)=sum_c p(c|S) X_qc.

If Z=0 the exact posterior is undefined. Duplicate real supports and size3 have
zero sampling probability and are reported separately from an incompatible pair.
The noisy condition uses fixed epsilon=.01 iid contaminated emissions, retaining
a_t; it does not silently extend the actual support-size distribution.

## Exact Exposures and Co-occurrence

    P(effective singleton i)=sum_c pi_c a_1(c) X_ic/n_c.
    P(ordered effective pair i,j)=sum_c pi_c a_2(c) X_ic X_jc/[n_c(n_c-1)].

The pair matrix has a zero diagonal and sums to P(t=2), not1. Divide by that
total only when explicitly conditioning on effective two-shot. Context selection
conditional on two-shot is pi_c a_2(c)/sum_c pi_c a_2(c). Pairwise positive
membership co-occurrence is instead sum_c pi_c X_ic X_jc, without size denominators.
Feature covariance is E_objects[X_c X_d]-E[X_c]E[X_d], a third, distinct object.

For three distinct hypothetical positive draws, condition the context prior on
n_c>=3 then divide each compatible term by n_c(n_c-1)(n_c-2). The actual sampler
NEVER draws three supports, so actual support-triple probability is zero. Reports
keep this hypothetical draw separate from three-object positive co-membership.

Let b_i=P(i in support), equal to singleton mass plus twice the pair row sum.
Unconditional positive membership is u_i=sum_c pi_c X_ic. Exhaustive query
exposures are P(i queried positive)=u_i-b_i and P(i queried negative)=1-u_i.
P(i queried)=1-b_i. Every real object appears exactly once somewhere in EVERY
episode. Therefore unlabeled whole-episode co-presence is trivial; the meaningful
structure lies in supports, roles and labels, not mere presence among all queries.

Support has2slots with2-t padding slots; query has Nslots, N-t real queries and
t copies of the zero-padding index. E[t]=sum_i b_i. Query padding is counted
multiple times in BCE, not collapsed. With loss .5CE+.5BCE_support+.5BCE_query,
an object's coefficient is .5 b_i/2 in support and .5(1-b_i)/N in queries. These
role weights change its training contribution even though every object appears.

## Entropy, Information and Redundancy

Context entropy is H[p(c|S)] in bits, effective label hypotheses exp2(H).
Expected information gain is E_S KL[p(c|S)||pi] in bits. We estimate this expectation
by actual-sampler episodes, with Monte Carlo SE and paired episode bootstrap
intervals. Real query uncertainty averages binary entropy of m(q|S) over q outside
S, matching exhaustive query exposure. Padding uncertainty is identically zero.
Group identical membership columns only for a separately reported entropy;
never merge labels or alter priors/matrices. Label-level entropy includes arbitrary
duplicate-label ambiguity, whereas the group entropy removes that contribution.

## Why Implemented Bayes Membership Is Loss-Optimal

Conditional on S, every real q outside S is included once with the same1/N query
loss weight regardless of c. Consequently the conditional Bernoulli target under
BCE is m(q|S). Support real targets are1, support padding and all query padding
targets0. The context CE optimum is p(c|S). These optima are jointly feasible for
unrestricted functions of identities, but need not be attainable by the network's
shared hidden representations or frozen semantic embeddings. KL and excess Brier
are predictive discrepancies, not estimates of one uniquely identified mechanism.

## Manuscript Protocol and Query Selection

Condition pi on 3<=n_c<N. Two distinct positive supports give likelihood
product X/(n_c)_2; singleton/three-shot inputs are outside this training protocol.
One additional positive and one negative query are drawn. For a real nonsupport q,
selection likelihood depends on its label and context. Define

    A_q=sum_c p(c|S) X_qc/(n_c-2),
    B_q=sum_c p(c|S) (1-X_qc)/(N-n_c).

The balanced-query BCE optimum is A_q/(A_q+B_q), generally NOT m(q|S). A query
inside S cannot be drawn in this protocol and its query optimum is undefined.
Our manuscript-membership and manuscript-loss conditions retain that distinction.

## Behavioral Link and Statistical Units

Original neural argument scoring uses logits. Exact membership is passed through
logit with numerical clip1e-7, then original forward/reverse sigmoid averaging,
argument-logit differences and original LCA where all drifts are defined. Exact
probabilities and saturation/undefined traces are saved. Unsupported cases are
NA, never negative responses or NaN argmax choices. Static models keep native
scores; no invented context-sensitive drift is assigned.

Paired contrasts intersect finite item IDs across both mechanisms/all neural seeds,
then recompute the same cluster-disjoint CV mappings. Cluster bootstrap weights
are multinomial resampling of the original item clusters; neural seeds are drawn
with replacement. A deterministic model contributes once per item draw, not four
fictitious seed observations. The vectorized Pearson/choice statistics are tested
against the original scorer under repeated-item samples. Difference-of-differences
uses the same item and seed draws for both environmental effects. No causal
mediation interpretation is licensed by these descriptive contrasts.
