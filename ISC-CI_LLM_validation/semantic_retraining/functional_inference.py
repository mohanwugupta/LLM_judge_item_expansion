"""Structured-error workflow reusing frozen posteriors and historical readouts."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study, mechanistic_noise as noise
from .functional_control import REPRESENTATIONS, representation
from .functional_prediction import structured_errors, train_theory, predict_theory
from .functional_math import error_decomposition


def historical():
    return study.read(study.previous.OUTPUT/'B/manifest.json')


def reference(environment,seed):
    return next(r for r in historical()['references'] if r['environment']==environment and r['seed']==seed and r['representation']=='ISC64')


def environment(label):
    return next(e for e in historical()['environments'] if e['id']==label)


def bank(ref):
    folder=study.previous.OUTPUT/'B/banks'/ref['id']
    if not (folder/'complete.json').exists():
        raise ValueError('Historical episode bank incomplete')
    study.done(folder)
    return folder/'episodes.npz'


def actual_memberships(env,rep,seed):
    if rep in ['R0','R3_joint','R5_PCA64','R6_SVD64']:
        folder=study.previous.OUTPUT/'D/conditions'/f'D_{env}_{rep}_seed{seed}'/'memberships'
        if not (folder/'complete.json').exists(): raise ValueError('Missing historical reconstruction')
        study.done(folder); return folder/'reconstruction.npz'
    folder=study.OUTPUT/'B/reconstructions'/f'{env}_{rep}_seed{seed}'
    if study.done(folder):
        return folder/'reconstruction.npz'
    from .hybrid_improvements_math import reconstruction
    matrix=pd.read_csv(reference(env,seed)['matrix'],index_col=0)
    h,_,_,provenance=representation(env,rep,seed)
    result=reconstruction(h,matrix.values)
    np.savez_compressed(folder/'reconstruction.npz',**{k:v for k,v in result.items() if k!='splits'})
    io.freeze(folder/'source.json',dict(provenance,splits=result['splits'],nested_ridge=True,
        query_protocol='existing all-context OOF known-object reconstruction; NOT unseen-concept generalization'))
    study.finish(folder); study.budget(); return folder/'reconstruction.npz'


def prepare():
    folder=study.OUTPUT/'B'; folder.mkdir(parents=True,exist_ok=True); path=folder/'manifest.json'
    if path.exists():
        return study.read(path)
    jobs=[]; sources={}; budgets={}
    for env in study.config()['primary_environments']:
        ref=reference(env,0); matrix=pd.read_csv(ref['matrix'],index_col=0); x=matrix.values
        with np.load(bank(ref)) as b:
            relevance=np.mean(b['train_cp'].astype(float)**2,axis=0)
        with np.load(actual_memberships(env,'R0',0)) as saved:
            z=saved['oof']
        rows=environment(env)['query_train']; xx=x[rows]; zz=z[rows]
        quartile=max(1,x.shape[1]//4); order=np.argsort(relevance,kind='stable')
        counts=[]
        for truth in [0,1]:
            rate=float(((xx==truth)&((zz>=.5)!=(truth==1))).sum()/max(1,(xx==truth).sum()))
            capacities=[int((x[:,ids]==truth).sum()) for ids in [order[:quartile],order[-quartile:]]]
            counts.append(min(round(rate*int((x==truth).sum())),*capacities))
        old_e=next(e for e in study.read(study.previous.OUTPUT/'A/manifest.json')['environments'] if e['id']==env)
        labels=pd.read_csv(Path(old_e['directory'])/'labels.csv').set_index('feature_id').task_id
        groups=labels.loc[matrix.columns].to_numpy(int)
        params=dict(false_positives=int(counts[0]),false_negatives=int(counts[1]),
                    relevance=relevance.tolist(),groups=groups.tolist(),
                    target_basis='seed0 native OOF reconstruction confusion on TRAINING queries only; reduced solely for quartile feasibility',
                    tolerance_mse=1e-12,tolerance_fpfn=1e-12,tolerance_prevalence_distortion=.005)
        io.freeze(folder/'matching'/f'{env}.json',params); budgets[env]=params
        for phase in ['train','validation','test']:
            for draw in [0,1]:
                seed=2026121400+100*study.config()['primary_environments'].index(env)+10*['train','validation','test'].index(phase)+draw
                matrices=structured_errors(x,relevance,groups,*counts,seed=seed)
                for family,z in matrices.items():
                    dest=folder/'corruptions'/env/f'{family}_{phase}_draw{draw}'; dest.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(dest/'memberships.npz',memberships=z.astype(np.float32))
                    io.freeze(dest/'matching.json',dict(seed=seed,phase=phase,draw=draw,family=family,
                        fp=int(((x==0)&(z==1)).sum()),fn=int(((x==1)&(z==0)).sum()),
                        mse=float(np.mean((z-x)**2)),prevalence_distortion=float(abs(z.mean(0)-x.mean(0)).mean()),
                        fixed_matrix=True,outcome_conditioned=False))
        for rep in REPRESENTATIONS:
            for seed in range(4):
                src=actual_memberships(env,rep,seed); sources[str(src)]=io.sha(src)
                reuse=rep in ['R0','R3_joint','R5_PCA64','R6_SVD64']
                ident=f'B_actual_{env}_{rep}_seed{seed}'
                fitdir=study.previous.OUTPUT/'D/conditions'/f'D_{env}_{rep}_seed{seed}'/'common_context' if reuse else folder/'readouts'/ident
                jobs.append(dict(id=ident,environment=env,condition=rep,kind='actual',family=rep,seed=seed,draw=0,
                    membership=str(src),reuse=reuse,fit_directory=str(fitdir),directory=str(folder/'cases'/ident)))
        for family in ['E1','E2','E3','E4','E5']:
            for draw in [0,1]:
                for seed in range(4):
                    ident=f'B_{env}_{family}_draw{draw}_seed{seed}'
                    jobs.append(dict(id=ident,environment=env,condition=family,kind='structured',family=family,
                        seed=seed,draw=draw,reuse=False,fit_directory=str(folder/'readouts'/ident),directory=str(folder/'cases'/ident)))
    # Historical controlled families already possess complete 80-pass independent heads.
    for old in historical()['jobs']:
        if old['environment'] not in study.config()['primary_environments'] or old['posterior']!='learned':
            continue
        ident='reuse_'+old['id']
        jobs.append(dict(id=ident,environment=old['environment'],condition=old['family'],kind='controlled',
            family=old['family'],level=old['level'],seed=old['seed'],draw=max(0,old['corruption_draw']),
            reuse=True,old_job=old,fit_directory=old['directory'],directory=str(folder/'cases'/ident)))
    record=dict(jobs=jobs,sources=sources,matching=budgets,
        new_application_fits=sum(not j['reuse'] for j in jobs),new_isc=0,new_ci=0,
        reused_readouts=sum(j['reuse'] for j in jobs),passes=80,
        fixed_corruption_matrices=True,oracle='E4/E5 marginal oracle is not a joint Bayes-optimal correction')
    io.freeze(path,record); return record


def memberships(job,phase,draw=None):
    draw=job['draw'] if draw is None else draw
    if job['kind']=='actual':
        with np.load(job['membership']) as z:
            return z['oof'].astype(np.float32)
    if job['kind']=='structured':
        path=study.OUTPUT/'B/corruptions'/job['environment']/f"{job['family']}_{phase}_draw{draw}"/'memberships.npz'
    else:
        old=job['old_job']; level=old['level']; d=draw; ph=phase
        if job['family']=='N0':
            level,d,ph=-1,-1,'identity'
        path=study.previous.OUTPUT/'B/corruptions'/job['environment']/f"{job['family']}_{level}_{ph}_draw{d}"/'memberships.npz'
    with np.load(path) as z:
        return z['memberships'].copy()


def fit_job(job,passes=80):
    if job['reuse']:
        path=Path(job['fit_directory'])/'epoch_0080.pt'
        if not path.exists():
            raise ValueError('Frozen source readout missing: '+str(path))
        return
    folder=Path(job['fit_directory'])
    if study.done(folder):
        return
    study.require_training_gate()
    from .mechanistic_readouts import fit_application
    e=environment(job['environment']); ref=reference(job['environment'],job['seed'])
    z=memberships(job,'train'); vz=memberships(job,'validation')
    with np.load(bank(ref)) as arrays:
        with study.blocking_lock(study.OUTPUT/'training_lock'):
            started=time.process_time()
            _,info=fit_application(arrays['train_cp'],z,noise.mask_queries(arrays['train_labels'],e['query_train']),
                arrays['validation_cp'],noise.mask_queries(arrays['validation_labels'],e['query_train']),
                folder,seed=job['seed'],passes=passes,maximum_passes=80,validation_membership=vz,budget=study.budget)
            if passes==1:
                io.freeze(folder/'profile.json',dict(pass1_cpu_seconds=time.process_time()-started,prefix_retained=True,parameters=info['parameters']))
                return
    study.finish(folder,new_ci_fit=False,new_isc_fit=False,passes=80)


def load_readout(job):
    from .environment_interactions_controls import LearnedQueryReadout
    import torch
    saved=torch.load(Path(job['fit_directory'])/'epoch_0080.pt',map_location='cpu',weights_only=False)
    model=LearnedQueryReadout(len(saved['model']['diagonal'])); model.load_state_dict(saved['model']); return model.eval()


def application_corrections(job,x,z,observed,p,entropy,labels):
    if job['kind']=='controlled':
        folder=Path(job['fit_directory'])
        return dict(process=study.read(folder/'estimated_process.json'),
                    recalibration=study.read(folder/'recalibration.json')['weights'],
                    training_only=True,reused_historical_family_specific_parameters=True)
    from .hybrid_improvements_math import fit_recalibration
    path=Path(job['fit_directory'])/'reliability.json'
    process=study.read(path) if job.get('reuse') and path.exists() else noise.estimate_process(x,z,observed,'N6')
    weights=fit_recalibration(p.astype(float)@z.astype(float).T,entropy,labels)
    return dict(process=process,recalibration=weights.tolist(),training_only=True,
                reused_historical_family_specific_parameters=bool(job.get('reuse') and path.exists()))


def freeze_predictions(job):
    folder=Path(job['directory'])/'prospective'
    if study.done(folder):
        return
    ref=reference(job['environment'],job['seed']); e=environment(job['environment'])
    x=pd.read_csv(ref['matrix'],index_col=0).to_numpy(float)
    z=memberships(job,'train')
    with np.load(bank(ref)) as arrays:
        p=arrays['train_cp']; exact=arrays['train_exact']; queries=e['query_train']
        observed=noise.observed_cells(len(x),x.shape[1],arrays['train_support'],arrays['train_generating'],queries)
        corrections=application_corrections(job,x,z,observed,p,arrays['train_entropy'],noise.mask_queries(arrays['train_labels'],queries))
        correction=corrections['process']
        io.freeze(folder/'application_corrections.json',corrections)
        ptest=arrays['test_cp']; records=[]; theory_info=[]
        # Each test noise realization has the same prospective TRAIN-error model.
        for name,zz in [('M1_direct',z),('M4_corrected',noise.correct_process(z,correction))]:
            theory=train_theory(x,zz,p,exact,queries,rank=8,support=arrays['train_support'])
            predictions=predict_theory(theory,ptest)
            for t,values in predictions.items():
                records.extend(dict(episode=i,theory=t,mechanism=name,predicted_risk=float(v)) for i,v in enumerate(values))
            theory_info.append(dict(mechanism=name,queries=theory['queries'],features=theory['features'],rank=theory['rank'],
                shrinkage=.5,conditional_bins=4,bin_counts=[v['episodes'] for v in theory['conditional']],
                global_mse=theory['global_mse'],predictive_inputs='training query errors and training posterior moments; test posterior only'))
        pd.DataFrame(records).to_csv(folder/'predictions.csv.gz',index=False)
        io.freeze(folder/'theory_information.json',theory_info)
    from .environment_interactions_controls import _array_hash
    io.freeze(folder/'source_binding.json',dict(training_membership_sha256=_array_hash(z),
        bank_sha256=io.sha(bank(ref)),test_membership_errors_not_used=True,test_downstream_losses_not_used=True,
        historical_conditions_are_retrospective_transfer=True,new_structured_draws_are_prospective=True))
    study.finish(folder)


def require_frozen_predictions(folder):
    if not (Path(folder)/'complete.json').exists():
        raise ValueError('Freeze predictions before any downstream scoring')
    study.done(folder)


def evaluate(job):
    folder=Path(job['directory'])/'evaluation'
    if study.done(folder):
        return
    prospective=Path(job['directory'])/'prospective'
    require_frozen_predictions(prospective)
    ref=reference(job['environment'],job['seed']); e=environment(job['environment'])
    x=pd.read_csv(ref['matrix'],index_col=0).to_numpy(float)
    corrections=study.read(prospective/'application_corrections.json'); readout=load_readout(job)
    from .hybrid_improvements_math import calibrated_probability
    records=[]; decomposition=[]
    with np.load(bank(ref)) as arrays:
        p=arrays['test_cp']; exact=arrays['test_exact']; support=arrays['test_support']; truth=arrays['test_truth']
        draws=[0] if job['kind']=='actual' or job['family']=='N0' else [0,1]
        for draw in draws:
            z=memberships(job,'test',draw); direct=p.astype(float)@z.astype(float).T
            pred=dict(M0_native=arrays['test_native'],M1_direct=direct,
                M2_recalibrated=calibrated_probability(direct,arrays['test_entropy'],corrections['recalibration']),
                M3_learned=noise._predict(readout,p,z),
                M4_corrected=p.astype(float)@noise.correct_process(z,corrections['process']).T,
                M5_membership_oracle=p.astype(float)@x.T,
                M_exact=exact.astype(float)@x.T)
            if job['kind']=='controlled':
                # Existing source process oracle is reused, never estimated from test loss.
                old=job['old_job']; level=old['level']; d=draw; ph='test'
                if job['family']=='N0': level,d,ph=-1,-1,'identity'
                params=study.read(study.previous.OUTPUT/'B/corruptions'/job['environment']/f"{job['family']}_{level}_{ph}_draw{d}"/'parameters.json')
                oracle=noise.oracle_process(job['environment'],job['family'],params)
                pred['M5_process_oracle']=p.astype(float)@noise.correct_process(z,oracle).T
            for mechanism,probability in pred.items():
                for scope,queries in [('known_query',e['query_train']),('heldout_query',e['query_test'])]:
                    losses=noise.episode_losses(probability,truth,support,queries)
                    for i in range(len(p)):
                        records.append(dict(episode=i,scope=scope,evaluation_draw=draw,mechanism=mechanism,
                            **{k:float(v[i]) for k,v in losses.items()}))
            q=np.asarray(e['query_test']); decomp=error_decomposition(p,exact,x[q],z[q])
            mask=~np.any(support[:,:,None]==q[None,None,:],axis=1)
            residual=decomp['squared']-(decomp['context_squared']+decomp['membership_squared']+decomp['cross'])
            if abs(residual).max()>1e-12:
                raise ValueError('Exact decomposition parity failed')
            for key in ['squared','context_squared','membership_squared','cross']:
                values=np.sum(decomp[key]*mask,axis=1)/mask.sum(1)
                decomposition.extend(dict(episode=i,evaluation_draw=draw,component=key,value=float(v)) for i,v in enumerate(values))
            np.savez_compressed(folder/f'query_predictions_draw{draw}.npz',**pred)
            from .functional_statistics import item_risk_bootstrap
            samples=item_risk_bootstrap(pred,truth,support,e['query_test'],study.config()['bootstrap_draws'])
            np.savez_compressed(folder/f'paired_item_risk_bootstraps_draw{draw}.npz',**samples)
            study.budget()
    pd.DataFrame(records).to_csv(folder/'episode_metrics.csv.gz',index=False)
    pd.DataFrame(decomposition).to_csv(folder/'exact_decomposition.csv.gz',index=False)
    study.finish(folder,prospective_sha256=io.sha(prospective/'complete.json'),test_truth_used_only_for_scoring=True)


def run(allow_training=False):
    record=prepare()
    if not allow_training:
        return dict(complete=False,new_application_fits=record['new_application_fits'])
    # Predicted risks are bound before evaluation, including every reused condition.
    for job in record['jobs']:
        freeze_predictions(job)
    from . import functional_predictive_validation as validation
    validation.freeze_empirical_predictions()
    for job in record['jobs']:
        fit_job(job); evaluate(job)
    validation.score()
    return dict(complete=True,new_readouts=record['new_application_fits'],reused_readouts=record['reused_readouts'],
                new_isc=0,new_ci=0)
