"""Finite-context experience distributions; no learned parameters or fitted priors."""
import math
import numpy as np
import torch
from scipy.special import xlogy


def entropy(p, axis=-1):
    return -np.sum(xlogy(p, p), axis=axis)/np.log(2)


class Experience:
    def __init__(self, x, prior=None, epsilon=.01):
        self.x = np.asarray(x, dtype=float)
        if self.x.ndim != 2 or not np.isin(self.x, [0, 1]).all(): raise ValueError('Binary matrix required')
        self.N, self.F = self.x.shape; self.n = self.x.sum(0); self.epsilon = epsilon
        if not 0 < epsilon < 1: raise ValueError('Fixed contamination must be between zero and one')
        p = np.ones(self.F) if prior is None else np.asarray(prior, float)
        if p.shape != (self.F,) or not np.isfinite(p).all() or (p < 0).any(): raise ValueError('Invalid prior')
        p = p*(self.n > 0)
        if p.sum() <= 0: raise ValueError('No nonempty positive-prior contexts')
        self.prior = p/p.sum(); self.size_mass = {1: np.where(self.n == 1, 1., .5)*(self.n > 0), 2: .5*(self.n >= 2)}
        _, self.duplicate_group = np.unique(np.packbits(self.x.T.astype(np.uint8), axis=1), axis=0, return_inverse=True)
        self.cache = {}

    def infer(self, support, variant='actual'):
        real = tuple(int(v) for v in support if int(v) != self.N); t = len(real)
        if any(i < 0 or i >= self.N for i in real): raise ValueError('Unknown object; only last row is padding')
        key = (tuple(sorted(real)), variant)
        if key in self.cache: return self.cache[key]
        status = 'defined'
        if len(set(real)) != t and variant!='noisy': status = 'duplicate_support'
        if t == 0 or (variant != 'uniform' and t not in [1, 2]) or (variant.startswith('manuscript') and t != 2):
            status = 'unsupported_support_size'
        p = self.prior.copy(); likelihood = np.zeros(self.F)
        if status == 'defined':
            compatible = self.x[list(real)].prod(0)
            if variant == 'uniform':
                # Explicit equal-compatible baseline, independent of any nonuniform actual prior.
                p = (self.n > 0).astype(float); p /= p.sum(); likelihood = compatible
            elif variant.startswith('manuscript'):
                p *= (self.n >= 3) & (self.n < self.N)
                if p.sum(): p /= p.sum()
                denom = self.n*(self.n-1)
                likelihood = np.divide(compatible, denom, out=np.zeros(self.F), where=denom > 0)
            elif variant == 'actual':
                denom = self.n if t == 1 else self.n*(self.n-1)
                likelihood = np.divide(compatible*self.size_mass[t], denom, out=np.zeros(self.F), where=denom > 0)
            elif variant == 'noisy':
                emission = (1-self.epsilon)*np.divide(self.x[list(real)], self.n, out=np.zeros((t, self.F)), where=self.n > 0)+self.epsilon/self.N
                likelihood = self.size_mass[t]*emission.prod(0)
            else: raise ValueError('Unknown inference variant: '+variant)
        weights = p*likelihood; z = weights.sum()
        if status == 'defined' and not z: status = 'zero_likelihood'
        posterior = weights/z if z else np.full(self.F, np.nan)
        result = dict(status=status, posterior=posterior, evidence=float(z), effective_size=t,
            entropy_bits=float(entropy(posterior)) if z else np.nan,
            information_gain_bits=float(np.sum(xlogy(posterior, np.divide(posterior,p,out=np.ones(self.F),where=p>0))))/np.log(2) if z else np.nan,
            compatible_contexts=int(np.count_nonzero(weights)),
            effective_hypotheses=float(2**entropy(posterior)) if z else np.nan,
            duplicate_group_entropy_bits=float(entropy(np.bincount(self.duplicate_group, weights=posterior))) if z else np.nan)
        self.cache[key] = result
        return result

    def support_probability(self,support,ordered=True):
        result=self.infer(support)
        return result['evidence']*(1 if ordered else math.factorial(result['effective_size']))

    def membership(self, posterior, queries=None):
        if queries is None: return np.clip(np.concatenate([np.asarray(posterior)@self.x.T,[0.]]),0,1)
        q=np.asarray(queries,int)
        if ((q<0)|(q>self.N)).any():raise ValueError('Unknown query index')
        p=np.asarray(posterior)@self.x[np.minimum(q,self.N-1)].T
        return np.clip(np.where(q==self.N,0.,p),0,1)

    def manuscript_query(self, posterior, support, queries):
        q = np.asarray(queries, int); safe = np.minimum(q,self.N-1); xx = self.x[safe]
        positive = (xx*np.divide(posterior,self.n-2,out=np.zeros(self.F),where=self.n>2)).sum(1)
        negative = ((1-xx)*np.divide(posterior,self.N-self.n,out=np.zeros(self.F),where=self.n<self.N)).sum(1)
        p = np.divide(positive,positive+negative,out=np.full(len(q),np.nan),where=positive+negative>0)
        p[np.isin(q,list(support)+[self.N])] = np.nan
        return p

    def moments(self):
        one = self.x@np.divide(self.prior*self.size_mass[1],self.n,out=np.zeros(self.F),where=self.n>0)
        w = np.divide(self.prior*self.size_mass[2],self.n*(self.n-1),out=np.zeros(self.F),where=self.n>1)
        pair = (self.x*w)@self.x.T; np.fill_diagonal(pair,0)
        inclusion = one+2*pair.sum(1)
        positive = self.x@self.prior
        return dict(support_one=one, support_pair=pair, support_inclusion=inclusion,
            positive_membership=positive, positive_query=positive-inclusion, negative_query=1-positive,
            support_padding=float(2-inclusion.sum()), query_padding=float(inclusion.sum()),
            positive_comembership=(self.x*self.prior)@self.x.T)

    def positive_draws(self, indices):
        """Hypothetical distinct positive draw, conditioned on enough positives, NOT 3-shot training."""
        indices = tuple(indices); t = len(indices); p = self.prior*(self.n >= t)
        if len(set(indices))!=t:return 0.
        if not p.sum(): return np.nan
        p /= p.sum(); denom = np.ones(self.F)
        for j in range(t): denom *= self.n-j
        return float(np.sum(np.divide(p*self.x[list(indices)].prod(0),denom,out=np.zeros(self.F),where=denom>0)))


class InferenceAdapter:
    """Original argument/LCA interface, using explicit contexts rather than hidden units."""
    def __init__(self, experience, variant, clip=1e-7):
        self.experience = experience; self.variant = variant; self.clip = clip; self.traces = []

    def eval(self): return self

    def get_context_rep(self, support):
        # Carry original support identities so manuscript query selection remains observable.
        return support.to(torch.float64)

    def get_ft_output(self, queries, context):
        rows = []
        for support, q in zip(context.numpy().astype(int), queries.numpy().astype(int)):
            result = self.experience.infer(support,self.variant)
            if result['status'] != 'defined': p = np.full(len(q),np.nan)
            elif self.variant == 'manuscript_loss': p = self.experience.manuscript_query(result['posterior'],support,q)
            else: p = self.experience.membership(result['posterior'],q)
            self.traces.append(dict(support=','.join(map(str,support)),queries=','.join(map(str,q)),
                status=result['status'],saturated=int(((p <= self.clip)|(p >= 1-self.clip)).sum())))
            p = np.clip(p,self.clip,1-self.clip); rows.append(np.log(p/(1-p)))
        return torch.tensor(np.array(rows),dtype=torch.float32).unsqueeze(-1)
