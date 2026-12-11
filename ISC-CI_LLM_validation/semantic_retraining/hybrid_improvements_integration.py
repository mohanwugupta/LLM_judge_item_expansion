"""Experiment3.2: correlated-evidence-safe, outcome-blind reliability controls."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study,causal_study,causal_execution
from .hybrid_improvements_math import covariance_weight,adaptive_weights,fit_gate,gate_inputs
from .hybrid_improvements_readouts import episodes,exact_probabilities,IntegrationAdapter
from .foundations_math import semantic_kernel
from .hybrid_improvements_application import behavior,diagnostic


def fit_rules(a,b,h,y):
    global_weight=covariance_weight(a,b,y);weights=[]
    for j in range(4):
        mask=np.minimum((h*4).astype(int),3)==j
        weights.append(covariance_weight(a[mask],b[mask],y[mask]) if mask.any() else global_weight)
    return np.array(weights),fit_gate(a,h,b,y)


def synthetic():
    folder=study.OUTPUT/'synthetic_integration'
    if study.done(folder):return
    rng=np.random.default_rng(20261215);y=rng.integers(2,size=(4000,1)).astype(float);rows=[]
    noise1=rng.normal(size=y.shape);noise2=rng.normal(size=y.shape)
    cases=[('context_reliable',.05,.4,False),('semantic_reliable',.4,.05,False),('both_reliable',.05,.05,False),('both_unreliable',.4,.4,False),('correlated',.25,.25,True)]
    for name,ca,cb,correlated in cases:
        a=np.clip(y+ca*noise1,0,1);b=np.clip(y+cb*(noise1 if correlated else noise2),0,1);w=covariance_weight(a[:2000],b[:2000],y[:2000]);p=w*a[2000:]+(1-w)*b[2000:]
        rows.append(dict(case=name,estimated_context_weight=w,mse=float(np.mean((p-y[2000:])**2)),fixed_half_mse=float(np.mean(((a[2000:]+b[2000:])/2-y[2000:])**2)),correlated_errors=correlated))
    a=y.copy();b=1-y;w=covariance_weight(a[:2000],b[:2000],y[:2000]);rows.append(dict(case='conflicting',estimated_context_weight=w,mse=float(np.mean((w*a[2000:]+(1-w)*b[2000:]-y[2000:])**2))))
    df=pd.DataFrame(rows)
    if not (df.loc[df.case.eq('context_reliable'),'estimated_context_weight'].iloc[0]>.9 and df.loc[df.case.eq('semantic_reliable'),'estimated_context_weight'].iloc[0]<.1):raise ValueError('Synthetic reliability calibration failed')
    df.to_csv(folder/'heldout_validation.csv',index=False);study.finish(folder,passed=True,independence_assumption=False)


def grid(use_hubs=False):
    from .hybrid_improvements_environments import prepare_intermediates
    from .hybrid_improvements_execution import intermediate_hub
    from summarize_isc_training import hub
    from .unified_training import encoder_values
    import torch
    sources=causal_study.sources();record=causal_execution.plan();mid=prepare_intermediates()['environments'];actual=sources['actual'];idx=sources['common'].matched_index.to_numpy(int)
    reference=next(e for e in record['environments'] if e['id']=='B0');x0=pd.read_csv(reference['context']['path'],index_col=0);cases=['intact','intermediate','degraded']
    for draw in range(3):
        endpoint=next(e for e in record['environments'] if e['id']==f'B1_draw{draw}')
        semantics={'intact':actual,'intermediate':pd.read_csv(mid[draw]['semantic'],index_col=0),'degraded':pd.read_csv(endpoint['semantic']['path'],index_col=0)}
        contexts={'intact':x0,'intermediate':pd.read_csv(mid[draw]['context'],index_col=0),'degraded':pd.read_csv(endpoint['context']['path'],index_col=0)}
        for si,sl in enumerate(cases):
            for ci,cl in enumerate(cases):
                for seed in (range(4) if use_hubs else [-1]):
                    name=f'{sl}_{cl}_draw{draw}_seed{seed}';folder=study.OUTPUT/('hub_grid' if use_hubs else 'raw_grid')/name
                    if study.done(folder):continue
                    matrix=contexts[cl]
                    if use_hubs:
                        if sl=='intact':values,_=encoder_values(sources['registry'],f'v6277_seed{seed}')
                        elif sl=='intermediate':values=intermediate_hub(draw,seed)
                        else:
                            j=next(j for j in record['jobs'] if j['kind']=='ISC' and j['environment']==endpoint['id'] and j['seed']==seed);values=hub(torch.load(j['checkpoint'],map_location='cpu',weights_only=True))
                        values=values[idx]
                    else:values=semantics[sl].iloc[idx].values.astype(float)
                    kernel=semantic_kernel(values,10);smooth=kernel@matrix.values
                    support,features,y=episodes(matrix.values,study.config()['readout_train_episodes'],20261216);cp=exact_probabilities(matrix.values,support)
                    a=cp@matrix.values.T;b=cp@smooth.T;h=-np.sum(cp*np.log(np.maximum(cp,1e-30)),1)/np.log(cp.shape[1]);weights,gate=fit_rules(a,b,h,y)
                    io.freeze(folder/'integration.json',dict(adaptive_weights=weights.tolist(),gate_weights=gate.tolist(),learned_gate_parameters=4,context_posterior='exact sampler posterior',semantic_input='frozen_hub64' if use_hubs else 'raw_semantic_features',no_human_supervision=True,oracle_corruption_levels_not_used=True))
                    sx,ff,yy=episodes(matrix.values,512,20261217);p=exact_probabilities(matrix.values,sx);truth=p@matrix.values.T;aa=truth;bb=p@smooth.T;hh=-np.sum(p*np.log(np.maximum(p,1e-30)),1)/np.log(p.shape[1]);w=adaptive_weights(hh,weights)
                    predictions={'context':aa,'fixed':.5*(aa+bb),'adaptive':w[:,None]*aa+(1-w[:,None])*bb,'gate':expit(gate_inputs(aa,hh,bb)@gate)*aa+(1-expit(gate_inputs(aa,hh,bb)@gate))*bb}
                    rows=[];intact=exact_probabilities(x0.values,sx)@x0.values.T
                    for rule,pred in predictions.items():
                        d,cal=diagnostic(pred,truth,sx);d['rule']=rule;d['intact_prediction_mse']=np.nanmean((pred-intact)**2,axis=1);rows.append(d)
                        adapter=IntegrationAdapter(matrix.values,kernel,rule=rule,parameters=weights if rule=='adaptive' else gate if rule=='gate' else None)
                        # Exact context-only predictions do not depend on a semantic-network seed.
                        if not (use_hubs and rule=='context' and seed!=0):
                            behavior(adapter,matrix,folder/rule,('hub' if use_hubs else 'raw')+'_'+sl+'_'+cl+'_'+rule,-1 if rule=='context' else seed,draw)
                    pd.concat(rows).to_csv(folder/'query_diagnostics.csv',index=False);np.savez_compressed(folder/'query_predictions.npz',support=sx,intact_reference=intact,**predictions)
                    study.finish(folder,semantic_level=sl,context_level=cl,draw=draw,seed=seed,posterior_kind='exact_not_native_head')


def native_one(network,matrix,ident,family,seed,draw=-1):
    from .hybrid_improvements_readouts import probabilities
    folder=study.OUTPUT/'native_integration'/ident
    if study.done(folder):return
    kernel=semantic_kernel(network.input_to_independent.weight.detach().numpy()[:-1],10);smooth=kernel@matrix.values
    sx,ff,y=episodes(matrix.values,study.config()['readout_train_episodes'],20261216);cp,h,_=probabilities(network,sx,matrix.values)
    a=cp@matrix.values.T;b=cp@smooth.T;weights,gate=fit_rules(a,b,h,y)
    io.freeze(folder/'integration.json',dict(adaptive_weights=weights.tolist(),gate_weights=gate.tolist(),parameters=dict(adaptive_entropy_bins=4,gate=4),no_true_corruption_input=True,training_supervision='generating-context query membership',shared_training_examples=True))
    support,features,y=episodes(matrix.values,512,20261217);p,h,native=probabilities(network,support,matrix.values);exact=exact_probabilities(matrix.values,support);truth=exact@matrix.values.T;a=p@matrix.values.T;b=p@smooth.T;w=adaptive_weights(h,weights);g=expit(gate_inputs(a,h,b)@gate)
    predictions=dict(native=native,context=a,fixed=.5*(a+b),adaptive=w[:,None]*a+(1-w[:,None])*b,gate=g*a+(1-g)*b);rows=[]
    for rule,pred in predictions.items():
        d,cal=diagnostic(pred,truth,support,p,exact,features,matrix.sum(0).values);d['rule']=rule;rows.append(d);cal.to_csv(folder/(rule+'_calibration.csv'),index=False)
        if rule!='native':behavior(IntegrationAdapter(matrix.values,kernel,network,rule,weights if rule=='adaptive' else gate if rule=='gate' else None),matrix,folder/rule,family+'_'+rule,seed,draw)
    pd.concat(rows).to_csv(folder/'query_diagnostics.csv',index=False);np.savez_compressed(folder/'query_predictions.npz',support=support,**predictions);study.finish(folder,seed=seed,draw=draw,family=family)


def native_models():
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_execution import plan,load
    references=[j for j in study.prepare()['references'] if j['representation']=='ISC64']
    for j in references:
        m,_=load_trained_model(Path(j['checkpoint']));native_one(m,pd.read_csv(j['matrix'],index_col=0),j['id'],j['environment']+'_ISC64_I',j['seed'])
    record=causal_execution.plan()
    for j in record['jobs']:
        if j['kind']!='CI' or not j['environment'].startswith('B1_draw'):continue
        if j['localization'] not in ['ISC','CI','BOTH']:continue
        env=next(e for e in record['environments'] if e['id']==j['context_environment']);m,_=load_trained_model(Path(j['checkpoint']));draw=int(j['environment'].rsplit('draw',1)[1]);sl,cl={'ISC':('degraded','intact'),'CI':('intact','degraded'),'BOTH':('degraded','degraded')}[j['localization']]
        native_one(m,pd.read_csv(env['context']['path'],index_col=0),j['id'],'native_'+sl+'_'+cl+'_I',j['seed'],draw)
    for j in plan()['jobs']:
        if j['kind']!='CI':continue
        m,x=load(j);native_one(m,x,j['id'],'native_'+j['semantic_level']+'_'+j['context_level']+'_I',j['seed'],j['draw'])


if __name__=='__main__':synthetic();grid()
