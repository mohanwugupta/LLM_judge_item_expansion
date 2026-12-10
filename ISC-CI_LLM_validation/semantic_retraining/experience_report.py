"""Evidence, figures and verified publication for Experiments1.2/2.3 only."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import ast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.special import xlogy

from leuven_expansion import stage1_collection as io
from . import experience_pipeline as study
from .experience_math import Experience
from .experience_evaluation import FOCAL,VARIANTS


def paired_interval(a,b,draws,seed):
    delta=np.asarray(a)-np.asarray(b);delta=delta[np.isfinite(delta)];rng=np.random.default_rng(seed)
    if not len(delta):return dict(difference=np.nan,ci_low=np.nan,ci_high=np.nan)
    means=delta[rng.integers(0,len(delta),(draws,len(delta)))].mean(1)
    return dict(difference=float(delta.mean()),ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)))


def crossed_interval(values,draws,seed):
    x=np.asarray(values,float);x=x[:,np.isfinite(x).all(0)]
    if not x.shape[1]:return dict(mean=np.nan,ci_low=np.nan,ci_high=np.nan,probes=0,seeds=x.shape[0])
    rng=np.random.default_rng(seed);weights=rng.multinomial(x.shape[1],np.full(x.shape[1],1/x.shape[1]),size=draws)
    means=weights@x.T/x.shape[1];chosen=rng.integers(0,x.shape[0],(draws,x.shape[0]));samples=np.take_along_axis(means,chosen,axis=1).mean(1)
    return dict(mean=float(x.mean()),ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),probes=x.shape[1],seeds=x.shape[0])


def publication_member(relative):
    p=Path(relative);return not (p.name.startswith('.env') or '.sqlite' in p.name or p.name.endswith(('_lock','.lock','.log','.tmp','.partial','.pyc')) or '__pycache__' in p.parts or 'static_inputs' in p.parts)


def corrected_neural_metrics():
    """Recompute only derived losses from saved probabilities, bounding roundoff."""
    output,report=study.locations();record=study.prepare();plans={p['id']:p for p in record['inventories']};targets={};rows=[];query_strata=[]
    for m in record['models']:
        key=m['inventory'];folder=report/'neural'/f"{m['condition']}_seed{m['seed']}"
        if key not in targets:
            matrix=pd.read_csv(plans[key]['matrix'],index_col=0);e=Experience(matrix.values)
            probes=pd.read_csv(report/'inventories'/key/'probes.csv');supports=np.array([list(map(int,s.split(','))) for s in probes.support])
            posterior=np.array([e.infer(s)['posterior'] for s in supports]);p=np.clip(posterior@e.x.T,0,1)
            mask=np.ones_like(p,dtype=bool)
            for i,s in enumerate(supports):mask[i,s[s<e.N]]=False
            targets[key]=(p,mask,probes,supports)
            np.savez_compressed(report/'inventories'/key/'actual_posterior_probabilities.npz',posterior=posterior,
                feature_ids=np.array(matrix.columns),support=supports)
        p,mask,probes,supports=targets[key]
        with np.load(folder/'neural_probabilities.npz') as saved:
            if not np.array_equal(saved['support'],supports):raise ValueError('Numerical correction changed probe identities')
            pred=np.clip(saved['query'][:,:p.shape[1]].astype(float),1e-7,1-1e-7)
        cross=-(p*np.log(pred)+(1-p)*np.log1p(-pred));oracle=-xlogy(p,p)-xlogy(1-p,1-p)
        f=pd.read_csv(folder/'probe_statistics.csv');f['query_logloss_excess']=np.where(mask,cross-oracle,0).sum(1)/mask.sum(1)
        f['query_brier_excess']=np.where(mask,(p-pred)**2,0).sum(1)/mask.sum(1)
        meta=pd.read_csv(report/'inventories'/key/'posterior_diagnostics.csv');meta=meta[meta.variant.eq('actual')][['probe','cross_category','categories_known','duplicate_group_entropy_bits']]
        f=f.merge(meta,on='probe',validate='one_to_one');f['condition']=m['condition'];f['seed']=m['seed'];f['inventory']=key
        f['ambiguity_stratum']=pd.cut(f.entropy_bits,[-np.inf,2,5,np.inf],labels=['<2bits','2-5bits','5+bits'])
        f['redundancy_stratum']=np.where(f.entropy_bits-f.duplicate_group_entropy_bits>.1,'duplicate_label_ambiguity','little_duplicate_ambiguity')
        rows.append(f)
        traces=pd.read_csv(folder/'query_traces.csv.gz');traces['query_prevalence_stratum']=pd.cut(traces.query_prevalence,[-np.inf,.05,.2,np.inf],labels=['<5%','5-20%','20%+'])
        for (scope,bin_id),g in traces.groupby(['scope','query_prevalence_stratum'],observed=True):
            finite=g.dropna(subset=['bayes_probability']);query_strata.append(dict(condition=m['condition'],seed=m['seed'],scope=scope,query_prevalence_stratum=bin_id,
                n=len(finite),mean_residual=float(finite.residual.mean()),mean_absolute_residual=float(finite.residual.abs().mean())))
    result=pd.concat(rows,ignore_index=True);result.to_csv(report/'all_neural_probe_statistics_corrected.csv.gz',index=False)
    pd.DataFrame(query_strata).to_csv(report/'query_prevalence_stratified_residuals.csv',index=False)
    io.atomic_json(output/'numerical_correction.json',dict(reason='Bound posterior membership roundoff to[0,1] before binary entropy/logloss',
        neural_forward_passes_repeated=False,old_diagnostics_preserved=True,same_supports_verified=True,changed_judgments=False))
    return result


def compile_tables():
    output,report=study.locations();record=study.prepare();summary=pd.read_csv(report/'experience_summary.csv').set_index('inventory');rows=[];uncertainty=[]
    for p in record['projections']:
        r=summary.loc[p['inventory']].to_dict();r.update(p);rows.append(r)
    pd.DataFrame(rows).to_csv(report/'common228_experience.csv',index=False)
    seen={}
    for m in record['models']:seen.setdefault(m['condition'],m['inventory'])
    pd.DataFrame([dict(condition=c,inventory=k,**summary.loc[k].to_dict()) for c,k in seen.items()]).to_csv(report/'actual_training_experience.csv',index=False)
    for p in record['inventories']:
        f=pd.read_csv(report/'inventories'/p['id']/'posterior_diagnostics.csv');f=f[f.scope.eq('episode')]
        a=f[f.variant.eq('actual')].set_index('probe');b=f[f.variant.eq('uniform')].set_index('probe')
        for field in ['entropy_bits','query_entropy_bits','effective_hypotheses']:
            uncertainty.append(dict(inventory=p['id'],metric=field,**paired_interval(a[field],b[field],2000,study.config()['seed']),
                unit='Paired Monte Carlo episodes under the actual sampler; actual minus uniform-compatible'))
    pd.DataFrame(uncertainty).to_csv(report/'sampler_weighting_paired_intervals.csv',index=False)
    allstats=corrected_neural_metrics();numeric=['context_kl','context_cross_entropy','query_brier_excess','query_logloss_excess','query_rank_correlation','neural_padding_probability','support_positive_error']
    allstats.groupby(['condition','seed','scope'])[numeric].mean().reset_index().to_csv(report/'neural_per_seed_summary.csv',index=False)
    intervals=[]
    for (condition,scope),part in allstats.groupby(['condition','scope']):
        for field in numeric:
            array=part.pivot(index='seed',columns='probe',values=field).to_numpy()
            intervals.append(dict(condition=condition,scope=scope,metric=field,**crossed_interval(array,2000,study.config()['seed']),
                uncertainty_unit='Crossed paired probe and neural seed; not semantic environments'))
    pd.DataFrame(intervals).to_csv(report/'neural_probe_seed_uncertainty.csv',index=False)
    # Derive context confidence calibration from full saved probabilities without more forward passes.
    calibration=[];strata=[]
    for m in record['models']:
        folder=report/'neural'/f"{m['condition']}_seed{m['seed']}";probes=pd.read_csv(report/'inventories'/m['inventory']/'probes.csv')
        with np.load(folder/'neural_probabilities.npz') as saved:cp=saved['context'];qp=saved['query']
        episode=probes.scope.eq('episode').to_numpy();truth=probes.generating_context.to_numpy(int)
        confidence=cp.max(1);correct=cp.argmax(1)==truth
        for j in range(10):
            mask=episode&(confidence>=j/10)&((confidence<(j+1)/10) if j<9 else confidence<=1)
            if mask.any():calibration.append(dict(condition=m['condition'],seed=m['seed'],bin=j,n=int(mask.sum()),confidence=float(confidence[mask].mean()),observed_accuracy=float(correct[mask].mean())))
    pd.DataFrame(calibration).to_csv(report/'context_calibration.csv',index=False)
    allstats['prevalence_stratum']=pd.cut(allstats.generating_prevalence,[0,1,3,np.inf],labels=['singleton','2-3','4+'])
    for fields in [['condition','seed','scope',field] for field in ['effective','prevalence_stratum','cross_category','ambiguity_stratum','redundancy_stratum']]:
        f=allstats.groupby(fields,observed=True)[numeric].agg(['mean','count']).reset_index();f.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in f.columns];strata.append(f.assign(stratification=fields[-1]))
    pd.concat(strata,ignore_index=True).to_csv(report/'neural_stratified_summary.csv',index=False)
    relationships=[]
    for a,b,label in FOCAL:
        pa=pd.read_csv(report/'inventories'/seen[a]/'common_pair_geometry.csv.gz');pb=pd.read_csv(report/'inventories'/seen[b]/'common_pair_geometry.csv.gz')
        pair=pa.merge(pb,on=['object_a','object_b'],suffixes=('_a','_b'),validate='one_to_one')
        for field in ['raw_cosine','ordered_support_pair','positive_comembership']:
            relationships.append(dict(comparison=label,metric=field,rank_correlation=float(spearmanr(pair[field+'_a'],pair[field+'_b']).statistic),mean_absolute_change=float((pair[field+'_a']-pair[field+'_b']).abs().mean()),
                total_a=float(pair[field+'_a'].sum()),total_b=float(pair[field+'_b'].sum())))
    pd.DataFrame(relationships).to_csv(report/'experience_environment_contrasts.csv',index=False)
    from .experience_evaluation import expansion_statistics
    expansion=expansion_statistics();gap=pd.read_csv(report/'behavior_gap_decomposition.csv')
    gap=gap[~gap.comparison.isin(expansion.comparison)]
    pd.concat([gap,expansion],ignore_index=True).to_csv(report/'behavior_gap_decomposition.csv',index=False)


def novel_predictions():
    output,report=study.locations();record=study.prepare();plans={p['id']:p for p in record['inventories']};candidates=[]
    for condition in ['v6277_restricted228_min4','random277_restricted228_min4','nova277_restricted228_min4','historical_human_min4']:
        m=next(m for m in record['models'] if m['condition']==condition and m['seed']==0);plan=plans[m['inventory']]
        matrix=pd.read_csv(plan['matrix'],index_col=0);e=Experience(matrix.values);names=matrix.index.tolist()
        probes=pd.read_csv(report/'inventories'/plan['id']/'probes.csv')
        with np.load(report/'neural'/f'{condition}_seed0'/'neural_probabilities.npz') as saved:neural=saved['query'].copy()
        pool=np.array([names.index(n) for n in record['common_names']])
        for i,r in enumerate(probes.itertuples()):
            if r.scope!='uniform_common':continue
            support=[int(j) for j in r.support.split(',') if int(j)<e.N];z=e.infer(support);p=e.membership(z['posterior'],pool);u=e.membership(e.infer(support,'uniform')['posterior'],pool);noisy=e.membership(e.infer(support,'noisy')['posterior'],pool)
            centroid=e.x[support].mean(0);den=np.linalg.norm(centroid)*np.linalg.norm(e.x[pool],axis=1);raw=np.divide(e.x[pool]@centroid,den,out=np.zeros(len(pool)),where=den>0)
            for pos,q in enumerate(pool):
                if q in support:continue
                diff=abs(float(neural[i,q])-p[pos]) if np.isfinite(p[pos]) else abs(float(neural[i,q])-.5)
                candidates.append(dict(condition=condition,support=json.dumps([names[j] for j in support]),query=names[q],
                    posterior_status=z['status'],exact_probability=p[pos],neural_probability=float(neural[i,q]),uniform_probability=u[pos],noisy_probability=noisy[pos],
                    centroid_cosine=raw[pos],context_entropy_bits=z['entropy_bits'],compatible_contexts=z['compatible_contexts'],disagreement=diff,
                    selection_uses_human_outcomes=False))
    frame=pd.DataFrame(candidates);frame.to_csv(report/'diagnostic_trial_candidates.csv.gz',index=False)
    selected=[]
    for condition,part in frame.groupby('condition'):
        for defined in [True,False]:
            group=part[part.exact_probability.notna().eq(defined)].sort_values('disagreement',ascending=False).drop_duplicates('support').head(3)
            selected.append(group)
    result=pd.concat(selected).head(24).copy()
    result['explanation']=np.where(result.exact_probability.notna(),'Environmental membership versus learned contextual generalization','No explicit compatible hypothesis versus distributed generalization')
    result['human_instruction']=['Suppose '+', '.join(json.loads(s))+' share a newly discovered property. How likely is '+q+' to have it? Rate0-100.' for s,q in zip(result.support,result['query'])]
    result['llm_prompt']=result.human_instruction+' Return only a numeric judgment; do not infer which model is preferred.'
    result['falsification']='A preregistered independent response closer to the competing prediction weakens the proposed account for this trial; do not tune after collecting outcomes.'
    result.to_csv(report/'novel_prediction_library.csv',index=False)


def annotate_trials():
    output,report=study.locations();record=study.prepare();f=pd.read_csv(report/'novel_prediction_library.csv');extra=[]
    categories={}
    for p in study.previous.prepare()['views']:
        if p['domain']=='common228':
            obj=pd.read_csv(p['objects']);categories.update(dict(zip(obj['name'],obj.category)))
    plans={p['id']:p for p in record['inventories']};cache={}
    for r in f.itertuples():
        m=next(m for m in record['models'] if m['condition']==r.condition)
        if m['inventory'] not in cache:
            matrix=pd.read_csv(plans[m['inventory']]['matrix'],index_col=0);cache[m['inventory']]=(matrix,Experience(matrix.values))
        matrix,e=cache[m['inventory']];names=json.loads(r.support);s=[matrix.index.get_loc(n) for n in names];z=e.infer(s)
        compatible=e.n[z['posterior']>0] if z['status']=='defined' else []
        extra.append(dict(cross_category_support=len({categories.get(n) for n in names})>1,
            minimum_compatible_context_prevalence=float(np.min(compatible)) if len(compatible) else np.nan,
            posterior_expected_context_prevalence=float(z['posterior']@e.n) if z['status']=='defined' else np.nan,
            duplicate_group_entropy_bits=z['duplicate_group_entropy_bits'],
            falsification_family='Explicit-context membership versus learned generalization, conditional on recorded scope'))
    pd.concat([f.drop(columns=list(extra[0]),errors='ignore'),pd.DataFrame(extra)],axis=1).to_csv(report/'novel_prediction_library.csv',index=False)


def figures():
    from .v6_training_evaluation import _matplotlib
    plt=_matplotlib();output,report=study.locations();dest=report/'figures';dest.mkdir(exist_ok=True);sources=report/'figure_source_tables';sources.mkdir(exist_ok=True);manifest=[]
    def save(fig,name,frame):
        path=dest/(name+'.png');source=sources/(name+'.csv');frame.to_csv(source,index=False);fig.tight_layout();fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)
        manifest.append(dict(figure=str(path),figure_sha256=io.sha(path),source_table=str(source),source_sha256=io.sha(source)))
    common=pd.read_csv(report/'common228_experience.csv');common=common[common.minimum.eq(4)]
    fig,ax=plt.subplots(figsize=(10,4.5));ax.bar(common.source,common.common_geometry_spearman,color='#347c80');ax.set(ylabel='Spearman r: Raw Cosine versus Support-Pair Probability',title='Geometry of Features Is Not Geometry of Experience');ax.tick_params(axis='x',rotation=25);save(fig,'01_geometry_and_experience',common)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5));x=np.arange(len(common))
    for ax,field,title in zip(axes,['entropy_bits','query_entropy_bits'],['Context Entropy','Query-Membership Entropy']):
        ax.bar(x-.18,common['uniform_'+field],.36,label='Uniform-compatible',color='#999999');ax.bar(x+.18,common['actual_'+field],.36,label='Sampler-correct',color='#347c80');ax.set_xticks(x,common.source,rotation=30,ha='right');ax.set_title(title);ax.set_ylabel('Bits; Same Actual-Sampler Probe Distribution');ax.legend(fontsize=8)
    save(fig,'02_sampler_correct_ambiguity',common)
    neural=pd.read_csv(report/'neural_per_seed_summary.csv');focus=[a for a,_,_ in FOCAL]+['historical_human_min4','random277_restricted228_min4'];neural=neural[neural.condition.isin(focus)&neural.scope.eq('episode')]
    fig,ax=plt.subplots(figsize=(12,5));parts=list(neural.groupby('condition',sort=False));ax.boxplot([p.context_kl.dropna() for _,p in parts],tick_labels=[n.replace('_restricted228_min4','').replace('_restricted293_min4','') for n,_ in parts]);ax.set_ylabel('Context KL to Exact Label Posterior (Nats)');ax.tick_params(axis='x',rotation=20);save(fig,'03_bayesian_vs_learned_context',neural)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,field in zip(axes,['query_brier_excess','query_logloss_excess']):
        ax.boxplot([p[field].dropna() for _,p in parts],tick_labels=[n.replace('_restricted228_min4','').replace('_restricted293_min4','') for n,_ in parts]);ax.set_title(field.replace('_',' ').title());ax.tick_params(axis='x',rotation=25)
    save(fig,'04_bayesian_vs_learned_queries',neural)
    stats=pd.read_csv(report/'deterministic_behavior_statistics.csv');actual=pd.read_csv(report/'actual_training_experience.csv');lookup=dict(zip(actual.condition,actual.inventory));rows=[]
    old=pd.read_csv(study.previous.previous.locations()[1]/'behavior/common_per_seed.csv')
    for condition in list(dict.fromkeys(focus)):
        for task in ['similarity','induction']:
            a=stats[stats.inventory.eq(lookup[condition])&stats.mechanism.eq('actual')&stats.task.eq(task)]
            b=old[old.condition.eq(condition)&old.task.eq(task)]
            rows.append(dict(condition=condition,task=task,exact_macro_pearson=float(a.pearson_r.mean()),neural_macro_pearson=float(b.pearson_r.mean()),note='Descriptive per-mechanism available-item means; paired inference uses shared-defined items separately'))
    table=pd.DataFrame(rows);fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,(task,f) in zip(axes,table.groupby('task')):
        x=np.arange(len(f));ax.bar(x-.18,f.exact_macro_pearson,.36,label='Exact',color='#347c80');ax.bar(x+.18,f.neural_macro_pearson,.36,label='Neural',color='#bd665c');ax.set_xticks(x,f.condition.str.replace('_restricted228_min4','').str.replace('_restricted293_min4',''),rotation=30,ha='right');ax.set_title(task.title()+' (Coverage Qualified)');ax.legend(fontsize=8)
    save(fig,'05_behavior_by_mechanism',table)
    gap=pd.read_csv(report/'behavior_gap_decomposition.csv');primary=[label for _,_,label in FOCAL[:3]]+['Full NOVA787 versus NOVA277 environments']
    part=gap[gap.metric.eq('paper_statistic')&gap.task.isin(['similarity','induction'])&gap.comparison.isin(primary)];fig,axes=plt.subplots(2,2,figsize=(14,10))
    for ax,(label,f) in zip(axes.flat,part.groupby('comparison',sort=False)):
        y=np.arange(len(f));ax.hlines(y,f.interaction_ci_low,f.interaction_ci_high,color='#888888');ax.scatter(f.difference_between_mechanisms,y,color='#347c80');ax.axvline(0,color='black',linewidth=.8);ax.set_yticks(y,f.task+': '+f.dataset,fontsize=7);ax.set_title(label,fontsize=10);ax.set_xlabel('Exact Environment Effect minus Neural Effect; Paired95% CI')
    save(fig,'06_environment_gap_decomposition',part)
    trials=pd.read_csv(report/'novel_prediction_library.csv');fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(trials));ax.plot(x,trials.exact_probability,'o',label='Exact',color='#347c80');ax.plot(x,trials.neural_probability,'x',label='Neural',color='#bd665c');ax.set(xlabel='Diagnostic Trial (Library Includes Stimulus Identities)',ylabel='Predicted Membership',ylim=(-.02,1.02));ax.legend();save(fig,'07_diagnostic_disagreement_trials',trials)
    io.freeze(report/'figure_manifest.json',manifest)


DERIVATIONS=r'''# Mathematical Derivations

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
'''


def write_reports():
    output,report=study.locations();record=study.prepare();common=pd.read_csv(report/'common228_experience.csv');common=common[common.minimum.eq(4)]
    neural=pd.read_csv(report/'neural_per_seed_summary.csv');gap=pd.read_csv(report/'behavior_gap_decomposition.csv');cov=pd.read_csv(report/'behavior_coverage.csv')
    def table(f):return '```text\n'+f.to_string(index=False,float_format=lambda v:f'{v:.4f}')+'\n```\n'
    (report/'MATHEMATICAL_DERIVATIONS.md').write_text(DERIVATIONS)
    audit='''# Sampler and Loss Audit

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
'''
    (report/'SAMPLER_AUDIT.md').write_text(audit)
    references=[]
    selected={'iscci_validation/dataio.py':{'__getitem__'},'iscci_validation/modeling.py':{'losses'},
        'semantic_retraining/rare_feature_sensitivity.py':{'__getitem__'},
        'semantic_retraining/capacity_exposure.py':{'fit'},'semantic_retraining/unified_training.py':{'context'},
        'iscci_validation/simulations.py':{'score_arguments','model_similarity_context_predictions','_lca_choice_probabilities'}}
    for relative,names in selected.items():
        path=study.ROOT/relative;source=path.read_text();lines=source.splitlines()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names:
                references.append(dict(file=relative,function=node.name,line=node.lineno,end_line=node.end_lineno,
                    sha256=io.sha(path),code='\n'.join(lines[node.lineno-1:node.end_lineno])))
    pd.DataFrame(references).to_csv(report/'sampler_code_references.csv',index=False)
    with (report/'SAMPLER_AUDIT.md').open('a') as handle:
        handle.write('\n## Exact Source Locations\n\n'+table(pd.DataFrame(references)[['file','function','line','end_line']]))
        handle.write('\nThe unchanged released SCM function receives numerical float copies of the binary matrix and an index explicitly named Name, matching its input contract. This avoids its integer in-place division error without changing any cell value or editing upstream code. Inputs are evaluated in batches smaller than228 to avoid its equal-shape paired-versus-cross-matrix ambiguity. Tversky remains single-premise only.\n')
    validation=json.loads((output/'validation.json').read_text());real=json.loads((output/'real_mc_validation.json').read_text())
    (report/'VALIDATION.md').write_text('# Validation Gate\n\n'+table(pd.DataFrame([dict(environment='synthetic',draws=validation['actual_sampler_mc']['draws'],passed=validation['passed'])]+[dict(environment=r['condition'],draws=r['draws'],passed=r['passed']) for r in real]))+'\n'+validation['stdout']+'\nAll MC errors, confidence bounds and target/padding checks are saved in the artifact JSONs. Synthetic tests cover exact enumeration, nonuniform priors, order, capping, duplicate contexts, no compatible contexts, independent/pairwise/parity populations and manuscript selection bias.\n')
    fields=['source','N','F','effective_one_mass','actual_entropy_bits','uniform_entropy_bits','actual_query_entropy_bits','actual_information_gain_bits']
    text='# Experiment1.2 Results\n\n## Question and Prediction\n\nHow do memberships and the sampler jointly induce experience? If margins alone suffice, the constrained V6/random environments should have indistinguishable experienced statistics. If support likelihood matters, uniform-compatible entropy should differ from sampler-correct entropy.\n\n'
    text+='## Validated Common228 Results\n\n'+table(common[fields])
    text+='\nExact matrices, contexts, priors and exposures accompany each actual inventory. Entropy/information expectations use128actual-sampler episodes, not an exact enumeration of all natural support sets; Monte Carlo SEs and paired weighting intervals are supplied. Full domains and projected common228 posteriors remain separate.\n\n'
    v6=common[common.source.eq('v6')].iloc[0];nova=common[common.source.eq('nova277')].iloc[0];original=common[common.source.eq('human_context')].iloc[0];human=common[common.source.eq('human_isc')].iloc[0]
    text+=f'Sampler correction reduces ambiguity but does not remove the NOVA/V6 ordering: posterior context entropy is {nova.actual_entropy_bits:.3f} versus {v6.actual_entropy_bits:.3f}bits, and query uncertainty is {nova.actual_query_entropy_bits:.3f} versus {v6.actual_query_entropy_bits:.3f}bits. Original human contexts have fewer posterior label hypotheses ({original.actual_entropy_bits:.3f}bits versus {human.actual_entropy_bits:.3f}bits for unified semantic features), yet greater query uncertainty ({original.actual_query_entropy_bits:.3f} versus {human.actual_query_entropy_bits:.3f}bits). Thus neither lower context entropy nor lower query uncertainty is by itself a demonstrated explanation of human prediction. Inventory size, prior entropy and duplicate groups must accompany these descriptors.\n\n'
    text+='## What Experience Means Here\n\nEvery real object is presented exactly once per episode across support and exhaustive queries. Unlabeled whole-episode co-occurrence therefore cannot explain model differences. Positive support co-occurrence, membership labels, context priors and unequal support/query loss weights can differ substantially. Hypothetical three-positive draws are not actual three-shot training episodes.\n\n'
    text+=table(pd.read_csv(report/'experience_environment_contrasts.csv'))
    text+='\nThese findings identify candidate environmental pathways, not their causal contribution to human prediction. Inventory size/exposure, semantic validity and learning constraints remain alternatives. NOVA expansion can change size-weighted support likelihoods among old objects despite unchanged restricted raw memberships. The next decisive comparison fixes the context inventory and varies only validated experience statistics; it is proposed, not run.\n'
    (report/'EXPERIMENT_1_2_RESULTS.md').write_text(text)
    focal=gap[gap.metric.eq('pearson_r')&gap.task.isin(['similarity','induction'])]
    macro=focal.groupby(['comparison','task'])[['exact_environment_difference','neural_environment_difference','difference_between_mechanisms']].mean().reset_index()
    text='# Experiment2.3 Results\n\n## Question and Competing Predictions\n\nDoes exact inference reproduce the environmental effects observed under neural inference? Environmental, learning-limitation, learned-generalization and interaction accounts make different predictions. Bayes-optimal training risk is not necessarily optimal human prediction.\n\n'
    text+='## Shared-Defined Behavioral Gap Decomposition\n\n'+table(macro)
    text+='\nThese are descriptive equal-dataset averages on shared-defined items. Per-dataset paired95% item/seed intervals are in behavior_gap_decomposition.csv; no macro significance or unique causal percentage is claimed. Exact mechanisms are deterministic, not four network seeds. Full behavior_coverage.csv retains every original dataset, including undefined or incompatible cases.\n\n'
    text+='## What the Contrasts Show\n\n'
    def values(label,task):
        f=macro[macro.comparison.eq(label)&macro.task.eq(task)].iloc[0]
        return f.exact_environment_difference,f.neural_environment_difference
    es,ns=values('V6 versus randomized V6','similarity');ei,ni=values('V6 versus randomized V6','induction')
    text+=f'**V6 versus randomized V6:** exact inference reproduces the direction and approximate average size of both observed gaps: similarity differences {es:+.3f} exact versus {ns:+.3f} neural, induction {ei:+.3f} versus {ni:+.3f}. This supports an environmental account within the constructed context system: meaningful applicability affects predictions even without learned inference. It is not an equivalence test, a causal percentage, or evidence that the two matrices have identical geometry.\n\n'
    es,ns=values('Unified versus original human contexts','similarity');ei,ni=values('Unified versus original human contexts','induction')
    text+=f'**Original versus unified human contexts:** the similarity effect reverses across mechanisms ({es:+.3f} exact versus {ns:+.3f} neural). Induction differences are {ei:+.3f} and {ni:+.3f}. The unified inventory is therefore not simply devoid of useful similarity knowledge. Context competition, fixed training exposure and the learned representation/readout remain competing explanations. The comparison does not isolate any one of them.\n\n'
    es,ns=values('NOVA versus V6','similarity');ei,ni=values('NOVA versus V6','induction')
    text+=f'**NOVA versus V6:** exact inference predicts lower similarity and induction agreement ({es:+.3f}, {ei:+.3f}); learned effects are {ns:+.3f}, {ni:+.3f}. The smaller neural induction cost is consistent with a useful distributed bias compensating for the explicit-context environment, not a universal learning failure. Per-dataset intervals still determine the strength of individual comparisons.\n\n'
    es,ns=values('Full NOVA787 versus NOVA277 environments','similarity');ei,ni=values('Full NOVA787 versus NOVA277 environments','induction')
    text+=f'**Full-domain NOVA expansion:** exact changes are {es:+.3f} similarity and {ei:+.3f} induction, whereas learned changes are {ns:+.3f} and {ni:+.3f}. The opposite point directions implicate an environment-by-learning/inference interaction, rather than a simple loss of raw semantic information. The encoder-only restricted-context control has an exactly zero Bayesian effect; matched-vocabulary and locked-context controls are reported separately. Opposite descriptive signs alone are not a significance test.\n\n'
    text+='The label "Expanded versus matched NOVA" in the tables denotes the encoder-only restricted-context control, NOT the full787-object generative environment. The full-domain comparison above is the primary environmental expansion contrast.\n\n'
    text+='## Frozen Neural Inference\n\n'+table(neural[neural.scope.eq('episode')].groupby('condition')[['context_kl','query_brier_excess','query_logloss_excess']].mean().reset_index())
    text+='\nContext KL is in nats; Brier and logloss excess compare real nonsupport queries with the exact posterior target, not with human judgments. Every registered checkpoint is probed against its ACTUAL matrix, not a projected surrogate. Context-label identities/order and duplicate groups remain intact. Uniform-common OOD probes, category/prevalence/redundancy/query strata and calibration are reported separately. No hidden-unit coordinates are aligned.\n\n'
    text+='## Coverage and Comparison Rules\n\nManuscript inference has fixed two-shot support, so singleton similarities are unsupported rather than silently extended. Three-premise exact actual-sampler inference is also unsupported. Zero shared hypotheses are distinct from unsupported support size. Noisy epsilon=.01 sensitivity is prespecified and not fit to behavior. Manuscript loss-optimal queries differ from theoretical membership because balanced query selection is informative. Padding and queries inside support are treated separately.\n\n'
    text+='Raw union-feature cosine and inverse-prevalence overlap are named static diagnostics. Centroid cosine is the original summed-premise overlap. Tversky and SCM use the released functions where their taxonomy/support requirements permit; static context-LCA extensions are not invented. No new PCA+CI model was trained. Qualitative phenomena remain separate from observed human tasks. Constant argument2 baselines and continuous preference correlations prevent interpreting directional preference alone as thematic sensitivity.\n\n'
    text+='## Interpretation Boundary\n\nA positive exact-minus-neural shared-item contrast supports a predictive learning limitation for that condition/task; a negative contrast supports a useful learned inductive bias or generalization, not proof of information absent from explicit contexts. Mechanism-dependent environmental effects favor interaction over a single geometry explanation, but do not identify representation learning versus context inference. Inspect item coverage and intervals before using either interpretation. The next controlled comparison should fix memberships/context inventory and isolate inference or episode exposure, not tune priors on humans.\n'
    (report/'EXPERIMENT_2_3_RESULTS.md').write_text(text)
    synthesis='''# Theoretical Synthesis

## What This Stage Adds

A feature matrix does not uniquely specify positive support experience. The same
matrix combined with different context priors, effective support probabilities or
query selection gives different optimal predictions. Size effects are therefore
computational consequences of a defined environment, not a free parameter fitted
to humans. Duplicate labels change hypothesis mass even when membership groups
are identical. The actual code's exhaustive queries make unlabelled episode-wide
object co-presence trivial; roles and targets, not presence alone, carry structure.

## Evidence For and Against the Accounts

The numerical decomposition in Experiment2.3 compares environmental effects under
both mechanisms on identical defined items. Similar directions are consistent with
an environmental pathway; different magnitudes or reversals leave a role for
learning/inference interactions. Neither pattern constitutes causal mediation.
Context KL/excess membership loss localize failure to match the identity-observing
training optimum, but cannot distinguish semantic compression from the shared
network's inference bottleneck. Good training-distribution inference does not
guarantee better human prediction.

No-compatible-feature cases test a meaningful generalization boundary, but exact
coverage is not a performance score. Unsupported three-shot trials and strict
manuscript singleton inputs are different issues and must not be combined with
semantic incompatibility. Noisy likelihood is an explicitly different environment,
not a hidden fallback. Available-item rankings and shared-item comparisons answer
different questions; the latter control item composition, while the former report
the full operational coverage of each mechanism.

## Consequences for Semantic Cognition

The evidence constrains a simple geometry-sufficiency account: raw geometry,
size-weighted support relationships, and a learned context-based readout are not
interchangeable. The strongest subsequent tests hold two of those fixed while
manipulating the third. The present findings do not establish a universal optimal
prior, an architecture improvement, or a uniquely causal percentage of a gap.
This stage stops after1.2/2.3, without interventions, training or new responses.
'''
    synthesis+='\n## Quantitative Localization\n\n'+table(macro)
    synthesis+='\nThe V6/random gap is already largely present under exact inference, supporting an environmental prediction pathway without assigning a causal fraction. The original/unified human similarity contrast reverses between mechanisms, and full-domain NOVA expansion has opposite exact and neural point directions. These observations weaken a universal environmental sufficiency account. The fixed-context encoder-only NOVA comparison has exactly zero environmental effect, whereas the matched-vocabulary encoder control changes neural predictions in the opposite induction direction from unrestricted-vocabulary encoder expansion. Representation accessibility, optimization and the coupled inference/readout remain alternatives; the available checkpoints do not uniquely separate them.\n'
    (report/'THEORETICAL_SYNTHESIS.md').write_text(synthesis)
    evidence=macro.copy()
    evidence['direction_matches']=np.sign(evidence.exact_environment_difference)==np.sign(evidence.neural_environment_difference)
    evidence['interpretation_limit']='Descriptive shared-item dataset averages; inspect paired intervals; no causal mediation or equivalence claim'
    evidence['alternative_explanations']='Inventory/exposure, duplicated hypotheses, frozen-encoder information/accessibility, shared hidden inference, stimulus coverage'
    evidence['next_test']='Hold the actual context inventory and object identities fixed before changing only inference or episode allocation'
    evidence.to_csv(report/'theoretical_evidence_table.csv',index=False)
    (report/'COMPETING_EXPLANATIONS.md').write_text('# Competing Explanations\n\n'+table(macro)+'\nEnvironmental: matched exact/neural effects support it; mismatch weakens sufficiency. Learning limitation: positive exact-minus-neural human and training-risk contrasts support it; neural advantages contradict a universal limitation. Learned generalization: neural performance on zero-compatible sets supports it only after separating support-size OOD and item coverage; failure there weakens it. Interaction: heterogeneous mechanism gaps support it; matched differences throughout weaken a strong interaction claim.\n\nRemaining confounds include duplicated hypotheses, incomplete original category metadata, task logit clipping, semantic-embedding aliasing, context inventory/exposure and historical training architecture constraints. All primary/negative results and shared-defined intervals are retained.\n')
    (report/'RECOMMENDED_INTERVENTIONS.md').write_text('''# Recommended Interventions: Not Executed

1. Hold the frozen encoder and common context inventory fixed; compare exact and
   neural readouts on a prespecified support library. Question: is a behavioral gap
   a context-inference limitation or shared environmental prediction? Equal outputs
   despite the gap would falsify that localization; no unique causal percentage.
2. Match context count/prevalence and total episodes before manipulating priors or
   exposure. Question: can original/unified human differences survive generic
   exposure matching? Recovery by size matching weakens a special-content account.
3. Preserve memberships while comparing specified support samplers under exact
   inference first. Question: which environmental co-occurrences change predictions
   without adding knowledge? If exact predictions are unchanged, neural changes
   would implicate learning exposure or representational constraints. Only construct
   a neural follow-up after its own authorization and frozen specification.

All three preserve external human tests; none tunes a prior, feature threshold or
scientific setting on human outcomes. Multiple environment draws are needed for
future environmental replication, not merely additional network seeds.
''')
    trials=pd.read_csv(report/'novel_prediction_library.csv')
    (report/'NOVEL_PREDICTIONS.md').write_text('# Novel Diagnostic Predictions: No Responses Collected\n\nSelected by model disagreement only from existing verified objects; no human-outcome selection. Predictions use seed0 for stimulus discovery, not evidence of seed-independent effect. The library records explicit support/query identities, posterior status, raw similarity, entropy, exact/uniform/noisy/neural predictions, proposed instructions and falsification. Zero-compatible and rare/broad membership contrasts are candidates, not a completed human experiment.\n\n'+table(trials[['condition','support','query','posterior_status','exact_probability','neural_probability']]))
    (report/'README.md').write_text('''# Experience Distributions and Exact Inference

Start with EXPERIMENT_1_2_RESULTS.md, EXPERIMENT_2_3_RESULTS.md and
THEORETICAL_SYNTHESIS.md. Every figure has a source table. Actual training
posteriors are NOT projected common-domain posteriors. Bayesian predictions are
stored once per inventory/variant; condition_prediction_map.csv maps checkpoints
to them. No network training, provider calls, random feature environments or new
responses were generated. Stop after1.2/2.3.

Reproduce from the repository root with published prior bundles restored:
```
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/iscci-experience-mpl
.venv/bin/python -m semantic_retraining.experience_pipeline --stage all
.venv/bin/python -m semantic_retraining.experience_pipeline --stage publish
```
The all stage validates, analyzes, probes frozen checkpoints, scores original
items, computes paired uncertainty, reports and finalizes; it cannot train or call
a provider. Existing completion markers verify cached outputs. Changed scientific
inputs require a new version. Manuscript unsupported inputs, exact zero-likelihood
cases, and static incompatible context comparisons remain explicit NA.
''')


def run():
    compile_tables();novel_predictions();figures();annotate_trials();write_reports()


def finalize():
    output,report=study.locations();record=study.prepare()
    if not json.loads((output/'statistics_complete.json').read_text())['complete']:raise ValueError('Statistics incomplete')
    validation=json.loads((output/'validation.json').read_text());real=json.loads((output/'real_mc_validation.json').read_text())
    if not validation['passed'] or not all(r['passed'] for r in real):raise ValueError('Validation failed')
    gaps=pd.read_csv(report/'behavior_gap_decomposition.csv')
    required={'V6 versus randomized V6','Unified versus original human contexts','NOVA versus V6','Full NOVA787 versus NOVA277 environments'}
    if not required<=set(gaps.comparison):raise ValueError('Primary full-environment contrast missing')
    tests=sorted((study.ROOT/'tests').glob('test_experience_*.py'))
    result=subprocess.run([sys.executable,'-m','pytest','-q']+list(map(str,tests)),capture_output=True,text=True)
    io.atomic_json(output/'final_tests.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    if result.returncode:raise ValueError('Final tests failed')
    sources=json.loads((output/'input_hashes.json').read_text());study.verify(sources)
    preserved=json.loads((study.previous.previous.locations()[0]/'evaluation_checkpoint_hashes.json').read_text());study.verify(preserved)
    for m in record['models']:
        marker=report/'neural'/f"{m['condition']}_seed{m['seed']}"/'complete.json';study.verify(json.loads(marker.read_text())['files'])
    for p in record['inventories']:study.verify(json.loads((report/'inventories'/p['id']/'complete.json').read_text())['files'])
    for f in json.loads((report/'figure_manifest.json').read_text()):study.verify({f['figure']:f['figure_sha256'],f['source_table']:f['source_sha256']})
    for folder in (report/'behavior_cache').iterdir():
        for marker in folder.glob('*.json'):study.verify(json.loads(marker.read_text())['files'])
    dependencies=[study.ROOT/'iscci_validation'/name for name in ['behavior.py','simulations.py','training.py','dataio.py','modeling.py']]
    dependencies += [study.ROOT/'semantic_retraining'/name for name in ['unified_evaluation.py','nova_comparisons.py','capacity_exposure.py','rare_feature_sensitivity.py']]
    code=list((study.ROOT/'semantic_retraining').glob('experience_*.py'))+tests+[study.CONFIG,study.SPEC,study.SPEC.parent/'EXECUTION_REQUEST.md']+dependencies
    manifest=dict(complete=True,experiments=['1.2','2.3'],reference_commit=study.config()['reference_commit'],
        models=len(record['models']),inventories=len(record['inventories']),neural_seeds_are_not_environments=True,
        primary_neural_statistics='all_neural_probe_statistics_corrected.csv.gz',initial_diagnostics_not_primary=True,
        provider_calls=0,new_training=0,new_randomized_matrices=0,python=sys.version,platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','scikit-learn']},
        source_hashes={str(p):io.sha(p) for p in code},input_hashes=sources,preserved_checkpoint_hashes=preserved,
        report_hashes={str(p):io.sha(p) for p in report.rglob('*') if p.is_file() and p.name!='reproducibility_manifest.json'})
    io.freeze(report/'reproducibility_manifest.json',manifest);io.atomic_json(output/'status.json',dict(complete=True,stage='1.2_and_2.3_complete',new_training=0,provider_calls=0))
    print(json.dumps(dict(complete=True,checkpoints=len(record['models']),inventories=len(record['inventories']),tests=result.stdout)),flush=True)


def publish():
    from .unified_publication import partition
    output,report=study.locations();manifest=json.loads((report/'reproducibility_manifest.json').read_text());study.verify(manifest['report_hashes']);study.verify(manifest['source_hashes'])
    files=sorted(p for base in [output,report] for p in base.rglob('*') if p.is_file() and publication_member(p.relative_to(base)))
    # Keep small summary reports direct; full probabilities and item traces are in bounded LFS bundles.
    groups=partition([(p,p.stat().st_size) for p in files],900_000_000);archives=[]
    for i,paths in enumerate(groups,1):
        path=study.ROOT/'inputs'/f'experience_bayes_20261209_outputs.part{i:02d}.tar.gz'
        if not path.exists():
            tmp=path.with_suffix('.partial')
            with tarfile.open(tmp,'w:gz',compresslevel=3) as bundle:
                for p in paths:bundle.add(p,arcname=str(p.relative_to(study.ROOT)),recursive=False)
            tmp.replace(path)
        hashes={str(p.relative_to(study.ROOT)):io.sha(p) for p in paths}
        with tarfile.open(path,'r:gz') as bundle:
            if set(bundle.getnames())!=set(hashes):raise ValueError('Archive members changed')
            for member in bundle:
                if not member.isfile():raise ValueError('Nonregular publication member')
                with bundle.extractfile(member) as handle:actual=hashlib.file_digest(handle,'sha256').hexdigest()
                if actual!=hashes[member.name]:raise ValueError('Publication byte mismatch')
        archives.append(dict(path=str(path),sha256=io.sha(path),bytes=path.stat().st_size,members=hashes))
    io.freeze(study.ROOT/'inputs/experience_bayes_20261209_publication_manifest.json',dict(complete=True,archives=archives,no_credentials_or_accounting_files=True))
    print(json.dumps(dict(complete=True,archives=len(archives),bytes=sum(a['bytes'] for a in archives))),flush=True)
