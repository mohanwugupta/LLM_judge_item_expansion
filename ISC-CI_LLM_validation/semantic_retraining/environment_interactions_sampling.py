"""Prespecified context priors; original native episode/training order preserved."""
from functools import partial
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study
from .experience_math import Experience,InferenceAdapter,entropy
from .rare_feature_sensitivity import RareFeatureDataset


def validate_prior(prior,features):
    p=np.asarray(prior,float)
    if p.shape!=(features,) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Strictly positive finite context prior required')
    return p/p.sum()


def concentrated_prior(raw,effective_fraction=.8):
    raw=np.asarray(raw,float)
    if raw.ndim!=1 or not np.isfinite(raw).all() or (raw<=0).any() or not 0<effective_fraction<=1:raise ValueError('Invalid weighting/concentration')
    log=np.log(raw);log-=log.max();target=effective_fraction*len(raw)
    def weights(power):
        p=np.maximum(np.exp(log*power),1e-12);return p/p.sum()
    if np.ptp(raw)==0:return np.ones(len(raw))/len(raw)
    lo,hi=0.,1.
    while 1/(weights(hi)**2).sum()>target and hi<1024:hi*=2
    if 1/(weights(hi)**2).sum()>target:return weights(hi)
    for _ in range(70):
        mid=(lo+hi)/2
        if 1/(weights(mid)**2).sum()>target:lo=mid
        else:hi=mid
    return weights((lo+hi)/2)


def posterior_batch(x,support,prior):
    x=np.asarray(x,float);s=np.asarray(support,int);N,F=x.shape;p=validate_prior(prior,F);n=x.sum(0)
    if s.ndim!=2 or s.shape[1]!=2 or (s<0).any() or (s>N).any() or (s[:,0]==N).any():raise ValueError('Native one/two-positive supports required')
    pair=s[:,1]!=N
    if np.any(pair&(s[:,0]==s[:,1])):raise ValueError('Repeated positive supports are not native episodes')
    one=np.divide(np.where(n==1,1.,.5),n,out=np.zeros(F),where=n>0)
    two=np.divide(.5,n*(n-1),out=np.zeros(F),where=n>1)
    likelihood=x[s[:,0]]*np.where(pair[:,None],x[np.minimum(s[:,1],N-1)]*two,one)
    values=likelihood*p;z=values.sum(1,keepdims=True)
    return np.divide(values,z,out=np.full_like(values,np.nan),where=z>0)


def prior_reweight(posterior,old_prior,new_prior):
    p=np.asarray(posterior,float);F=p.shape[-1]
    weight=validate_prior(new_prior,F)/validate_prior(old_prior,F);q=p*weight
    return np.divide(q,q.sum(-1,keepdims=True),out=np.full_like(q,np.nan),where=q.sum(-1,keepdims=True)>0)


class ContextPriorDataset(RareFeatureDataset):
    def __init__(self,matrix,prior,*args,**kwargs):
        super().__init__(matrix,*args,**kwargs);self.prior=validate_prior(prior,matrix.shape[1]);self.uniform=np.all(self.prior==self.prior[0])

    def __getitem__(self,index):
        if self.uniform:return super().__getitem__(index)
        # Only this first draw differs from RareFeatureDataset/the native sampler.
        task=int(np.random.choice(self.df.shape[1],p=self.prior));requested=int(np.random.choice(self.n))
        negative=np.random.permutation(self.task_to_idxs[task]['negative']);positive=np.random.permutation(self.task_to_idxs[task]['positive'])
        actual=min(requested,len(positive));support=positive[:actual];query=np.concatenate([negative,positive[actual:]])
        if actual<self.max_n:support=np.concatenate([support,np.full(self.max_n-actual,len(self.df),dtype=np.int64)])
        if actual>min(self.n):query=np.concatenate([query,np.full(actual-min(self.n),len(self.df),dtype=np.int64)])
        self.sampling_stats['requested_one' if requested==1 else 'requested_two']+=1
        self.sampling_stats['effective_one' if actual==1 else 'effective_two']+=1
        self.sampling_stats['capped_two_to_one']+=int(requested==2 and actual==1)
        return dict(support_x=support,support_y=self.dense_fts[support,task],support_c=np.full(len(support),task),query_x=query,query_y=self.dense_fts[query,task],query_c=np.full(len(query),task))


def sample_episodes(x,prior,count,seed):
    frame=pd.DataFrame(x);dataset=ContextPriorDataset(frame,prior,n_sequences=count,n_shot=(1,2));state=np.random.get_state();np.random.seed(seed)
    support=[];features=[]
    try:
        for i in range(count):
            row=dataset[i];support.append(row['support_x']);features.append(row['support_c'][0])
    finally:np.random.set_state(state)
    s=np.array(support);f=np.array(features);y=np.asarray(x,float)[:,f].T.copy()
    for i,row in enumerate(s):y[i,row[row<len(frame)]]=np.nan
    return s,f,y


def information_weights(x,draws_per_feature=8):
    """Uniform-prior expected context-identification KL, separate from membership KL."""
    x=np.asarray(x,float);N,F=x.shape;n=x.sum(0);rng=np.random.default_rng(202612111);prior=np.ones(F)/F;ident=np.zeros(F)
    for start in range(0,F,64):
        ids=np.arange(start,min(start+64,F));supports=[]
        for f in ids:
            members=np.flatnonzero(x[:,f])
            for _ in range(draws_per_feature):
                k=min(int(rng.integers(1,3)),len(members));supports.append(rng.choice(members,k,replace=False).tolist()+[N]*(2-k))
        post=posterior_batch(x,np.array(supports),prior)
        ident[ids]=(np.log2(F)-entropy(post)).reshape(len(ids),draws_per_feature).mean(1)
    q=x.mean(1).clip(1e-12,1-1e-12)
    query=(-x*np.log(q[:,None])-(1-x)*np.log1p(-q[:,None])).mean(0)
    return np.maximum(ident,1e-8),np.maximum(query,1e-8)


def policy_priors(x,categories,effective_fraction=.8,identification=None):
    x=np.asarray(x,float);N,F=x.shape;n=x.sum(0)
    if (n==0).any():raise ValueError('Empty contexts cannot be sampled')
    cats=np.unique(categories);counts=np.array([x[np.asarray(categories)==c].sum(0) for c in cats]);freq=counts/n
    bridge=entropy(freq,axis=0)/max(np.log2(len(cats)),1.)
    if identification is None:identification,query=information_weights(x)
    else:
        q=x.mean(1).clip(1e-12,1-1e-12);query=(-x*np.log(q[:,None])-(1-x)*np.log1p(-q[:,None])).mean(0)
    bases={'A1_prevalence':n,'A2_specificity':N/n,'A3_identification':identification,'A3_membership':np.maximum(query,1e-8),'A4_taxonomic':1.001-bridge,'A5_cross_category':.001+bridge}
    result={'A0_uniform':dict(prior=np.ones(F)/F,draw=-1)}
    for name,raw in bases.items():
        p=concentrated_prior(raw,effective_fraction);result[name]=dict(prior=p,draw=-1,concentration_target_met=bool(abs(1/(p*p).sum()-effective_fraction*F)<1e-5))
        for draw in range(3):
            rng=np.random.default_rng(202612112+100*list(bases).index(name)+draw)
            result[f'{name}_shuffled{draw}']=dict(prior=rng.permutation(p),parent=name,draw=draw)
    return result


def experience_statistics(x,prior,episodes=400*1024):
    e=Experience(x,prior);moments=e.moments()
    support_mass=np.concatenate([moments['support_one'],moments['support_pair'].ravel()])
    return dict(context_prior_entropy_bits=float(entropy(e.prior)),support_set_entropy_bits=float(entropy(support_mass)),effective_contexts=float(1/(e.prior**2).sum()),entropy_effective_contexts=float(2**entropy(e.prior)),expected_exposure=e.prior*episodes,**moments)


def prepare():
    folder=study.OUTPUT/'A';path=folder/'manifest.json'
    if path.exists():return study.read(path)
    folder.mkdir(parents=True,exist_ok=True);(study.REPORT/'A').mkdir(parents=True,exist_ok=True)
    from . import causal_study
    categories=causal_study.sources()['categories'];entries=[];fit_jobs=[]
    for env in ['human_original','human_unified','v6','nova']:
        refs=[j for j in study.references() if j['environment']==env and j['representation']=='ISC64'];matrix=pd.read_csv(refs[0]['matrix'],index_col=0)
        x=matrix.values;policies=policy_priors(x,categories,study.config()['sampling_effective_fraction'])
        for name,record in policies.items():
            p=record['prior'];pfile=folder/env/name/'prior.npy';pfile.parent.mkdir(parents=True,exist_ok=True);np.save(pfile,p)
            entries.append(dict(environment=env,policy=name,prior=str(pfile),prior_sha256=io.sha(pfile),matrix=refs[0]['matrix'],draw=record['draw'],parent=record.get('parent'),concentration_target_met=record.get('concentration_target_met',True)))
            primary=name in study.config()['sampling_primary'] or any(name.startswith(k+'_shuffled') for k in study.config()['sampling_primary'])
            if env in ['human_unified','v6'] and primary:
                for ref in refs:
                    ident=f"A_{env}_{name}_seed{ref['seed']}"
                    fit_jobs.append(dict(id=ident,kind='CI',environment=env,policy=name,seed=ref['seed'],draw=record['draw'],matrix=ref['matrix'],reference=ref['checkpoint'],prior=str(pfile),prior_sha256=io.sha(pfile),directory=str(folder/'models'/ident)))
    record=dict(policies=entries,jobs=fit_jobs,uniform_references_reused=True,primary_selection='specificity versus cross-category exposure and all three independent shuffled controls each; fixed before new behavioral evaluation',targeted_replication='Exact inference across original human and NOVA; new neural replication deferred unless a specific primary interaction motivates it',new_fits=len(fit_jobs))
    io.freeze(path,record);return record


def jobs():return prepare()['jobs']


def policy_family(name):return name.rsplit('_shuffled',1)[0]+'_shuffled' if '_shuffled' in name else name


def prior_binding_record(job,state):
    state=Path(state)
    saved=torch.load(state,map_location='cpu',weights_only=False)
    if saved['signature']['seed']!=job['seed']:raise ValueError('Native state seed does not match sampling prior binding')
    if state.parent.name.startswith('epoch_') and state.parent.name!=f"epoch_{int(saved['epoch']):04d}":raise ValueError('Saved state epoch does not match its milestone')
    return dict(id=job['id'],seed=job['seed'],prior_sha256=job['prior_sha256'],state_sha256=io.sha(state),epoch=int(saved['epoch']),native_signature=saved['signature'])


def write_prior_binding(job,state):
    state=Path(state);io.freeze(state.parent/'sampling_binding.json',prior_binding_record(job,state))


def verify_prior_binding(job,state):
    state=Path(state);path=state.parent/'sampling_binding.json'
    if not path.exists():raise ValueError('Unattested sampling prior for saved state; refuse ambiguous resume')
    record=study.read(path)
    if record['state_sha256']!=io.sha(state):raise ValueError('Saved state/prior binding changed')
    if record!=prior_binding_record(job,state):raise ValueError('Saved state/prior binding changed')


def identical_training_state(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(identical_training_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(identical_training_state(x,y) for x,y in zip(a,b))
    return a==b


def replay_prior_attestation(job,matrix,embedding,state,epochs):
    """Validation-only replay compares complete state contents, never serialization."""
    from . import capacity_exposure as native
    state=Path(state);before=io.sha(state);previous=torch.load(state,map_location='cpu',weights_only=False)
    if previous['epoch']!=epochs:raise ValueError('Attestation epoch/state mismatch')
    start=time.process_time()
    with tempfile.TemporaryDirectory(prefix='iscci-prior-attestation-') as directory:
        native.fit(matrix,embedding,job['seed'],128,epochs,directory=Path(directory),milestones=(epochs,))
        replay=torch.load(Path(directory)/f'epoch_{epochs:04d}/training_state.pt',map_location='cpu',weights_only=False)
        if not identical_training_state(replay,previous):raise ValueError('Full training state/RNG does not reproduce the claimed context prior')
    if io.sha(state)!=before:raise ValueError('Attestation changed original state')
    write_prior_binding(job,state)
    value=dict(passed=True,state_sha256=before,prior_sha256=job['prior_sha256'],exact_weights_metrics_adam_rng_counts_signature=True,replayed_epochs=epochs,old_state_bytes_unchanged=True,cpu_seconds=time.process_time()-start,validation_only_not_new_condition=True)
    io.freeze(state.parent/'prior_attestation.json',value);return value


def attest_initial_prefix(job,matrix,embedding,state):
    """Bind the two original measured prefixes only after exact deterministic replay."""
    from . import capacity_exposure as native
    state=Path(state)
    if (state.parent/'sampling_binding.json').exists():verify_prior_binding(job,state);return
    path=study.OUTPUT/'A/prefix_profile.json'
    profiled={r['id'] for r in study.read(path)['profiles']} if path.exists() else set()
    if job['id'] not in profiled or state.parent.name!='epoch_0002':raise ValueError('Unattested state is not an original measured two-epoch prefix')
    replay_prior_attestation(job,matrix,embedding,state,2)


def analytical():
    root=study.OUTPUT/'A';summary=[]
    for entry in prepare()['policies']:
        folder=root/'analytical'/entry['environment']/entry['policy']
        if not study.done(folder):
            matrix=pd.read_csv(entry['matrix'],index_col=0);x=matrix.values;p=np.load(entry['prior']);stats=experience_statistics(x,p)
            arrays={k:v for k,v in stats.items() if isinstance(v,np.ndarray)};np.savez_compressed(folder/'experience_moments.npz',**arrays)
            s,f,y=sample_episodes(x,p,8192,202612113);posterior=posterior_batch(x,s,p);truth=posterior@x.T
            counts=np.bincount(f,minlength=len(p));expected=p*len(f);stat=float(np.sum((counts-expected)**2/expected))
            mc=np.array([(s==i).any(1).mean() for i in range(len(x))]);err=float(np.max(abs(mc-stats['support_inclusion'])))
            qerr=float(np.max(abs(np.nansum(y,axis=0)/len(y)-stats['positive_query'])))
            check=dict(episodes=len(f),pearson_chisquare=stat,context_sampler_pass=bool(stat<len(p)+8*np.sqrt(2*len(p))),maximum_support_exposure_error=err,maximum_positive_query_exposure_error=qerr,role_exposure_pass=bool(max(err,qerr)<.04))
            if not all(check[k] for k in ['context_sampler_pass','role_exposure_pass']):raise ValueError('Monte Carlo/nonuniform sampler parity failed')
            query_entropy=entropy(np.stack([truth.clip(0,1),1-truth.clip(0,1)],-1));query_entropy[~np.isfinite(y)]=np.nan
            row={k:v for k,v in stats.items() if not isinstance(v,np.ndarray)};row.update(environment=entry['environment'],policy=entry['policy'],draw=entry['draw'],posterior_entropy_bits=float(entropy(posterior).mean()),query_membership_uncertainty_bits=float(np.nanmean(query_entropy)),**check)
            io.atomic_json(folder/'summary.json',row);pd.DataFrame(dict(context=matrix.columns,prior=p,expected_episodes=stats['expected_exposure'],observed_mc=counts)).to_csv(folder/'exposure.csv',index=False)
            np.savez_compressed(folder/'diagnostic_episodes.npz',support=s[:512],generating=f[:512],posterior=posterior[:512],query=truth[:512])
            # Exact behavioral inference uses the manipulated prior, not the old uniform one.
            from .hybrid_improvements_application import behavior
            behavior(InferenceAdapter(Experience(x,p),'actual'),matrix,folder/'behavior','A_exact_'+entry['environment']+'_'+policy_family(entry['policy']),-1,entry['draw'])
            study.finish(folder,prior_sha256=entry['prior_sha256'])
        summary.append(study.read(folder/'summary.json'));study.budget()
    pd.DataFrame(summary).to_csv(study.REPORT/'A/experience_summary.csv',index=False)


def fit(job,epochs=400):
    from . import capacity_exposure as native
    from iscci_validation.training import load_trained_model,save_checkpoint
    from .transfer_embeddings import SETTINGS
    folder=Path(job['directory'])
    if epochs==400 and study.done(folder):
        meta=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        if (meta.get('provenance',{}).get('prior_sha256')!=job['prior_sha256'] or meta.get('condition')!=job['id'] or meta.get('epoch')!=400 or meta.get('seed')!=job['seed']):raise ValueError('Completed checkpoint context prior/identity mismatch')
        return
    matrix=pd.read_csv(job['matrix'],index_col=0);reference,_=load_trained_model(Path(job['reference']));embedding=reference.input_to_independent.weight.detach().clone();p=np.load(job['prior'])
    if io.sha(Path(job['prior']))!=job['prior_sha256']:raise ValueError('Frozen sampling prior changed')
    with study.training_lock(),patch.object(native,'RareFeatureDataset',partial(ContextPriorDataset,prior=p)):
        torch.set_num_threads(1);states=sorted(folder.glob('epoch_*/training_state.pt'))
        if states:
            attest_initial_prefix(job,matrix,embedding,states[-1]);verify_prior_binding(job,states[-1])
            if study.read(states[-1].parent/'sampling_binding.json')['epoch']>epochs:raise ValueError('Resume epoch exceeds requested exposure')
        def hook(epoch,model,curve):
            state=folder/f'epoch_{epoch:04d}/training_state.pt'
            if state.exists():write_prior_binding(job,state)
            if epoch%25==0:study.budget()
        model,curve=native.fit(matrix,embedding,job['seed'],128,epochs,directory=folder,milestones=tuple(sorted({2,100,400,epochs})),resume=states[-1] if states else None,epoch_hook=hook)
    if epochs==400:
        save_checkpoint(folder/'checkpoint.pt',model,matrix,job['id'],job['seed'],400,SETTINGS,dict(prior_sha256=job['prior_sha256'],only_context_selection_changed=True))
        curve.to_csv(folder/'training_metrics.csv',index=False);study.finish(folder,extra_files=[folder/'epoch_0400/training_state.pt']+list(folder.glob('epoch_*/sampling_binding.json')))


class PriorReweightedAdapter:
    def __init__(self,network,matrix,prior):self.network=network;self.x=np.asarray(matrix,float);self.prior=prior
    def eval(self):self.network.eval();return self
    def get_context_rep(self,support):return self.network.get_context_rep(support)
    def get_ft_output(self,queries,context):
        with torch.no_grad():p=torch.softmax(self.network.context_to_task_output(context),-1).numpy()
        q=prior_reweight(p,np.ones(len(self.prior))/len(self.prior),self.prior)@self.x.T;q=np.column_stack([q,np.zeros(len(q))]);q=np.take_along_axis(q,queries.numpy(),1)
        return torch.logit(torch.tensor(q,dtype=torch.float32).clamp(1e-7,1-1e-7)).unsqueeze(-1)


def evaluate(job):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_application import behavior
    from .environment_interactions_controls import stable_diagnostic as diagnostic
    from .hybrid_improvements_readouts import probabilities,QueryAdapter
    folder=study.OUTPUT/'A/evaluation'/job['id']
    if study.done(folder):return
    matrix=pd.read_csv(job['matrix'],index_col=0);x=matrix.values;prior=np.load(job['prior']);model,_=load_trained_model(Path(job['directory'])/'checkpoint.pt');uniform,_=load_trained_model(Path(job['reference']))
    models={'native':model,'explicit':QueryAdapter(model,x,matrix.columns.tolist(),matrix.columns.tolist()),'uniform_posterior_reweighted':PriorReweightedAdapter(uniform,x,prior)}
    rows=[]
    for distribution,p in [('own',prior),('common_uniform',np.ones(x.shape[1])/x.shape[1])]:
        s,f,y=sample_episodes(x,p,512,202612114);post=posterior_batch(x,s,p);truth=post@x.T;own_post=posterior_batch(x,s,prior);own_truth=own_post@x.T
        cp,h,native=probabilities(model,s,x);up,_,uniform_native=probabilities(uniform,s,x)
        predictions={'native':native,'explicit':cp@x.T,'uniform_native':uniform_native,'uniform_explicit':up@x.T,'uniform_posterior_reweighted':prior_reweight(up,np.ones(x.shape[1])/x.shape[1],prior)@x.T}
        for mode,q in predictions.items():
            predicted_post=up if mode.startswith('uniform') else cp
            if mode=='uniform_posterior_reweighted':predicted_post=prior_reweight(up,np.ones(x.shape[1])/x.shape[1],prior)
            d,c=diagnostic(q,truth,s,predicted_post,post,f,x.sum(0));own,_=diagnostic(q,own_truth,s)
            d['own_prior_excess_brier']=own.excess_brier;d['own_prior_excess_logloss']=own.excess_logloss
            d['mechanism']=mode;d['evaluation_distribution']=distribution;rows.append(d)
        np.savez_compressed(folder/(distribution+'_predictions.npz'),support=s,generating=f,exact_posterior=post,own_prior_posterior=own_post,truth=truth,own_prior_truth=own_truth,**predictions)
    pd.concat(rows).to_csv(folder/'query_diagnostics.csv',index=False)
    for name,adapter in models.items():behavior(adapter,matrix,folder/name,'A_'+job['environment']+'_'+policy_family(job['policy'])+'_'+name,job['seed'],job['draw'])
    study.finish(folder)


def run(allow_training=False):
    analytical()
    if allow_training:
        for job in jobs():fit(job);evaluate(job);study.budget()
        summarize()


def summarize():
    from .hybrid_improvements_analysis import reference_frames
    from .foundations_completion_math import paired_difference
    from .causal_evaluation import holm
    from iscci_validation.behavior import metrics_for_items,cross_validated_mapping
    folder=study.OUTPUT/'A/statistics'
    if study.done(folder):return
    frames=[]
    for f in reference_frames():
        family=f.family.iloc[0]
        for env in ['human_original','human_unified','v6','nova']:
            if family==env+'_ISC64_Q0_native':
                f=f.copy();f['family']='A_'+env+'_A0_uniform_native';frames.append(f)
    for path in sorted((study.OUTPUT/'A').rglob('items.csv.gz')):frames.append(pd.read_csv(path,low_memory=False))
    frame=pd.concat(frames,ignore_index=True);summaries=[];coverage=[];contrasts=[]
    for key,part in frame.groupby(['family','draw','seed','task','dataset'],observed=True):
        ident=dict(zip(['family','draw','seed','task','dataset'],key));valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
        coverage.append(dict(**ident,total=len(part),defined=len(valid)))
        if key[3]!='phenomena' and len(valid)>=3:summaries.append(dict(**ident,**metrics_for_items(cross_validated_mapping(valid,5))))
    comparisons=[]
    for env in ['human_unified','v6']:
        for policy in study.config()['sampling_primary']:
            for mode in ['native','explicit']:
                family='A_'+env+'_'+policy+'_'+mode;uniform='A_'+env+'_A0_uniform_native';shuffled='A_'+env+'_'+policy+'_shuffled_'+mode
                comparisons.extend([(family,uniform),(family,shuffled)])
            comparisons.append(('A_'+env+'_'+policy+'_explicit','A_'+env+'_'+policy+'_native'))
    for (task,dataset),part in frame[frame.task.ne('phenomena')].groupby(['task','dataset'],observed=True):
        for a,b in comparisons:
            for metric in ['pearson_r','paper_statistic']:
                try:r=paired_difference(part,a,b,metric=metric,draws=2000)
                except ValueError:continue
                contrasts.append(dict(task=task,dataset=dataset,**r))
    table=pd.DataFrame(contrasts)
    if len(table):table['holm_p']=table.groupby(['task','metric']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    pd.DataFrame(summaries).to_csv(study.REPORT/'A/behavior_statistics.csv',index=False);pd.DataFrame(coverage).to_csv(study.REPORT/'A/coverage.csv',index=False);table.to_csv(study.REPORT/'A/paired_contrasts.csv',index=False)
    diagnostics=[]
    for path in (study.OUTPUT/'A/evaluation').glob('*/query_diagnostics.csv'):
        f=pd.read_csv(path);f['model']=path.parent.name;diagnostics.append(f)
    if diagnostics:
        d=pd.concat(diagnostics,ignore_index=True);d.to_csv(study.REPORT/'A/query_diagnostics.csv.gz',index=False)
        d.groupby(['model','mechanism','evaluation_distribution']).agg(excess_brier=('excess_brier','mean'),excess_logloss=('excess_logloss','mean'),context_kl=('context_kl','mean')).reset_index().to_csv(study.REPORT/'A/computational_summary.csv',index=False)
    frame.to_csv(folder/'all_items.csv.gz',index=False);study.finish(folder)
