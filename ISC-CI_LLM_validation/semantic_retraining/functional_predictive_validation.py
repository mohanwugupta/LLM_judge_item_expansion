"""Prospective empirical risk responses, grouped transfers and paired scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study, functional_inference as workflow, mechanistic_noise as noise
from .functional_prediction import train_theory,predict_theory
from .functional_statistics import fit_risk_response,predictive_metrics,shared_draw_weights
from .hybrid_improvements_math import calibrated_probability
from .environment_interactions_controls import bootstrap_summary,correct_families

THEORIES=['T0','T1','T2','T3','T4']


def response_training_table():
    folder=study.OUTPUT/'B/empirical_response_training'
    if study.done(folder): return pd.read_csv(folder/'training.csv')
    rows=[]
    for job in workflow.prepare()['jobs']:
        if job['kind']!='controlled': continue
        workflow.require_frozen_predictions(Path(job['directory'])/'prospective')
        ref=workflow.reference(job['environment'],job['seed']); e=workflow.environment(job['environment'])
        x=pd.read_csv(ref['matrix'],index_col=0).to_numpy(float); q=np.array(e['query_train'])
        z=workflow.memberships(job,'train'); vz=workflow.memberships(job,'validation')
        correction=study.read(Path(job['directory'])/'prospective/application_corrections.json')
        with np.load(workflow.bank(ref)) as bank:
            p=bank['validation_cp']; truth=bank['validation_exact'].astype(float)@x[q].T
            support=bank['validation_support']; valid=~np.any(support[:,:,None]==q[None,None,:],axis=1)
            direct=p.astype(float)@vz.astype(float).T
            predictions=dict(M1_direct=direct,
                M2_recalibrated=calibrated_probability(direct,bank['validation_entropy'],correction['recalibration']),
                M3_learned=noise._predict(workflow.load_readout(job),p,vz),
                M4_corrected=p.astype(float)@noise.correct_process(vz,correction['process']).T)
            descriptors={}
            for basis,zz in [('direct',z),('corrected',noise.correct_process(z,correction['process']))]:
                theory=train_theory(x,zz,bank['train_cp'],bank['train_exact'],q,rank=8,support=bank['train_support'])
                descriptors[basis]={name:float(v.mean()) for name,v in predict_theory(theory,p).items()}
            for mechanism,prob in predictions.items():
                risk=float(np.sum(((prob[:,q]-truth)**2)*valid)/valid.sum())
                rows.append(dict(job_id=job['id'],environment=job['environment'],family=job['family'],level=job['level'],
                    seed=job['seed'],draw=job['draw'],group=f"{job['environment']}/{job['family']}/{job['level']}",
                    mechanism=mechanism,risk=risk,**descriptors['corrected' if mechanism=='M4_corrected' else 'direct']))
        study.budget()
    frame=pd.DataFrame(rows); frame.to_csv(folder/'training.csv',index=False)
    io.freeze(folder/'information.json',dict(outcomes='expected query risk on VALIDATION episodes, TRAINING query objects only',
        predictors='TRAIN-query membership moments; frozen validation posterior; no test query errors',
        controlled_conditions_only=True,all_seeds_and_draws_of_condition_grouped=True,
        independent_env_count=2,never_uses_actual_representation_outcomes=True))
    study.finish(folder); return frame


def freeze_empirical_predictions():
    folder=study.OUTPUT/'B/empirical_predictions'
    if study.done(folder): return
    training=response_training_table(); rows=[]; models=[]
    for job in workflow.prepare()['jobs']:
        pred=pd.read_csv(Path(job['directory'])/'prospective/predictions.csv.gz')
        base=pred.groupby(['mechanism','theory']).predicted_risk.mean().unstack()
        source=training
        regimes=[('independent_draw_and_query',source)]
        if job['kind']=='actual': regimes=[('controlled_to_actual_representation',source)]
        if job['kind']=='structured': regimes=[('controlled_to_new_error_family',source)]
        if job['kind']=='controlled':
            regimes.extend([('heldout_noise_family',source[source.family!=job['family']]),
                ('heldout_noise_level',source[~((source.environment==job['environment'])&(source.level==job['level']))])])
        regimes.append(('leave_environment_out',source[source.environment!=job['environment']]))
        item_predictions={}
        for regime,fit in regimes:
            for mechanism in ['M1_direct','M2_recalibrated','M3_learned','M4_corrected']:
                data=fit[fit.mechanism==mechanism]
                vector=base.loc['M4_corrected' if mechanism=='M4_corrected' else 'M1_direct']
                for k,theory in enumerate(THEORIES):
                    columns=THEORIES[:k+1]
                    # Cache each response by its exact fit-condition inventory.
                    signature=study.identity(dict(mechanism=mechanism,columns=columns,groups=sorted(data.group.unique())))
                    if signature not in _RESPONSE_CACHE:
                        _RESPONSE_CACHE[signature]=fit_risk_response(data[columns].values,data.risk.values,data.group.values)
                        fitted=_RESPONSE_CACHE[signature]; model=fitted['model']; scaler=model[0]; ridge=model[1]
                        models.append(dict(signature=signature,mechanism=mechanism,theory=theory,alpha=fitted['alpha'],
                            groups=fitted['fit_groups'],fit_rows=fitted['fit_rows'],scaler_mean=scaler.mean_.tolist(),
                            scaler_scale=scaler.scale_.tolist(),coefficients=ridge.coef_.tolist(),intercept=float(ridge.intercept_),
                            interval_radius=fitted['radius'],interval=fitted['interval']))
                    fitted=_RESPONSE_CACHE[signature]
                    v=vector[columns].to_numpy(float)
                    prediction=float(fitted['model'].predict(v[None])[0]); radius=fitted['radius']
                    basis='M4_corrected' if mechanism=='M4_corrected' else 'M1_direct'
                    item_x=pred[pred.mechanism==basis].pivot(index='episode',columns='theory',values='predicted_risk')[columns].to_numpy()
                    item_key=regime+'__'+mechanism+'__'+theory
                    item_predictions[item_key]=fitted['model'].predict(item_x)
                    outside=bool(((v<data[columns].min().values)|(v>data[columns].max().values)).any())
                    rows.append(dict(job_id=job['id'],environment=job['environment'],condition=job['condition'],family=job['family'],
                        kind=job['kind'],seed=job['seed'],training_draw=job['draw'],level=job.get('level',-1),regime=regime,
                        mechanism=mechanism,theory=theory,predicted_risk=prediction,interval_low=prediction-radius,
                        interval_high=prediction+radius,extrapolating_predictors=outside,fit_signature=signature,
                        prediction_is_empirical_not_identity=True,actual_representations_all_heldout=True,item_prediction_key=item_key))
        target=folder/'item_predictions'; target.mkdir(exist_ok=True)
        np.savez_compressed(target/(job['id']+'.npz'),**item_predictions)
        study.budget()
    pd.DataFrame(rows).to_csv(folder/'predictions.csv.gz',index=False)
    io.freeze(folder/'response_coefficients.json',models)
    io.freeze(folder/'registration.json',dict(training_table_sha256=io.sha(study.OUTPUT/'B/empirical_response_training/training.csv'),
        test_outcomes_not_scored_by_this_workflow=True,condition_grouping='environment/family/level; all training draws and seeds stay together',
        leave_representation_out='all actual representations held out simultaneously; no actual-representation fitting',
        conditional_intervals='grouped-CV residual bands; coverage evaluated rather than assumed',
        known_old_results_not_new_confirmation=True))
    study.finish(folder,extra_files=list((folder/'item_predictions').glob('*.npz')))


_RESPONSE_CACHE={}


def score():
    folder=study.OUTPUT/'B/statistics'; report=study.REPORT/'B'; report.mkdir(parents=True,exist_ok=True)
    if study.done(folder): return
    if not (study.OUTPUT/'B/empirical_predictions/complete.json').exists():
        raise ValueError('Empirical predictions must be frozen before downstream outcomes')
    summaries=[]; decompositions=[]; information=[]; item_intervals=[]; risk_boots={}
    for job in workflow.prepare()['jobs']:
        path=Path(job['directory'])/'evaluation'
        if not (path/'complete.json').exists(): raise ValueError('Incomplete downstream case: '+job['id'])
        frame=pd.read_csv(path/'episode_metrics.csv.gz')
        risk_boots[job['id']]={}
        for bootfile in sorted(path.glob('paired_item_risk_bootstraps_draw*.npz')):
            with np.load(bootfile) as samples:
                for mechanism in samples.files:
                    risk_boots[job['id']].setdefault(mechanism,[]).append(samples[mechanism].copy())
        for mechanism,arrays in risk_boots[job['id']].items():
            risk_boots[job['id']][mechanism]=np.stack(arrays)
            values=np.mean(arrays,axis=0)
            item_intervals.append(dict(job_id=job['id'],environment=job['environment'],seed=job['seed'],mechanism=mechanism,
                ci_low=float(np.nanquantile(values,.025)),ci_high=float(np.nanquantile(values,.975)),
                bootstrap='paired episode/query bootstrap; seed/noise uncertainty combined in predictive contrasts'))
        for (mechanism,scope,draw),g in frame.groupby(['mechanism','scope','evaluation_draw']):
            summaries.append(dict(job_id=job['id'],environment=job['environment'],condition=job['condition'],kind=job['kind'],
                family=job['family'],seed=job['seed'],training_draw=job['draw'],level=job.get('level',-1),
                mechanism=mechanism,scope=scope,evaluation_draw=draw,**{m:float(g[m].mean()) for m in ['brier','excess_brier','log_loss']}))
        d=pd.read_csv(path/'exact_decomposition.csv.gz')
        for (component,draw),g in d.groupby(['component','evaluation_draw']):
            decompositions.append(dict(job_id=job['id'],environment=job['environment'],condition=job['condition'],kind=job['kind'],
                seed=job['seed'],training_draw=job['draw'],evaluation_draw=draw,component=component,value=float(g.value.mean())))
        info=study.read(Path(job['directory'])/'prospective/theory_information.json')[0]
        source=pd.read_csv(Path(job['directory'])/'prospective/predictions.csv.gz')
        r=source[(source.mechanism=='M1_direct')&(source.theory=='T2')].predicted_risk.mean()
        information.append(dict(job_id=job['id'],environment=job['environment'],condition=job['condition'],kind=job['kind'],
            seed=job['seed'],global_training_mse=info['global_mse'],training_error_posterior_prediction=float(r)))
    outcomes=pd.DataFrame(summaries); outcomes.to_csv(report/'observed_inference_risks.csv',index=False)
    pd.DataFrame(decompositions).to_csv(report/'exact_error_decomposition.csv',index=False)
    pd.DataFrame(information).to_csv(report/'global_and_relevant_error.csv',index=False)
    pd.DataFrame(item_intervals).to_csv(report/'paired_item_risk_intervals.csv',index=False)
    prediction=pd.read_csv(study.OUTPUT/'B/empirical_predictions/predictions.csv.gz')
    observed=outcomes[outcomes.scope=='heldout_query'].groupby(['job_id','mechanism']).excess_brier.mean().rename('observed_risk').reset_index()
    joined=prediction.merge(observed,on=['job_id','mechanism'],validate='many_to_one')
    joined.to_csv(report/'predicted_versus_observed.csv.gz',index=False)
    metrics=[]; uncertainty=[]
    for key,g in joined.groupby(['environment','kind','regime','mechanism','theory']):
        metrics.append(dict(zip(['environment','kind','regime','mechanism','theory'],key),
            **predictive_metrics(g.predicted_risk,g.observed_risk,g.interval_low,g.interval_high)))
    pd.DataFrame(metrics).to_csv(report/'predictive_metrics.csv',index=False)
    # Resample condition clusters, paired network seeds and training draws; model
    # seeds are not treated as independent semantic environments.
    for key,g in joined.groupby(['environment','kind','regime','mechanism']):
        baseline=g[g.theory=='T0']
        for theory in THEORIES[1:]:
            paired=g[g.theory==theory].merge(baseline,on='job_id',suffixes=('_a','_b'),validate='one_to_one')
            rng=np.random.default_rng(20261214); samples=[]
            labels=(paired.condition_a.astype(str)+'/'+paired.level_a.astype(str)).to_numpy()
            unique=np.unique(labels)
            def improvement(w,pa=None,pb=None,yy=None):
                pa=paired.predicted_risk_a.values if pa is None else pa
                pb=paired.predicted_risk_b.values if pb is None else pb
                yy=paired.observed_risk_a.values if yy is None else yy
                a=np.sqrt(np.average((pa-yy)**2,weights=w))
                b=np.sqrt(np.average((pb-yy)**2,weights=w))
                return float((b-a)/b) if b>0 else np.nan
            draws=study.config()['bootstrap_draws']; episode_rng=np.random.default_rng(20261214)
            episode_weights=episode_rng.multinomial(512,np.full(512,1/512),size=draws)/512
            pboots=[[],[]]; yboots=[]
            paired_rows=list(paired.itertuples())
            cohort=[str(r.condition_a)+'/'+str(r.level_a) for r in paired_rows]
            sizes=[len(risk_boots[r.job_id][key[3]]) for r in paired_rows]
            draw_weights=shared_draw_weights(cohort,sizes,draws)
            for row,counts in zip(paired_rows,draw_weights):
                path=study.OUTPUT/'B/empirical_predictions/item_predictions'/(row.job_id+'.npz')
                with np.load(path) as saved:
                    pboots[0].append(episode_weights@saved[row.item_prediction_key_a])
                    pboots[1].append(episode_weights@saved[row.item_prediction_key_b])
                values=risk_boots[row.job_id][key[3]]
                # Evaluation-draw uncertainty is crossed with the paired item draw.
                yboots.append(np.sum(counts.T*values,axis=0))
            pa,pb=[np.asarray(v) for v in pboots]; yy=np.asarray(yboots)
            for i in range(draws):
                counts=dict(zip(unique,rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))))
                w=np.array([counts[v] for v in labels],float)
                for col in ['seed_a','training_draw_a']:
                    levels=np.unique(paired[col]); c=dict(zip(levels,rng.multinomial(len(levels),np.full(len(levels),1/len(levels)))))
                    w*=paired[col].map(c).values
                samples.append(improvement(w,pa[:,i],pb[:,i],yy[:,i]) if w.sum() else np.nan)
            value=improvement(np.ones(len(paired)))
            uncertainty.append(dict(zip(['environment','kind','regime','mechanism'],key),theory=theory,
                relative_rmse_improvement=value,**bootstrap_summary(value,samples),
                independent_environments=1,model_seeds=4,condition_clusters=len(unique),
                item_uncertainty='paired episode/query resampling crossed with condition, neural seed, training and evaluation noise draws; frozen risk-fit coefficients'))
            study.budget()
    contrast=correct_families(pd.DataFrame(uncertainty),['kind','regime','mechanism'])
    contrast.to_csv(report/'paired_predictive_improvement.csv',index=False)
    gaps=outcomes.pivot_table(index=['job_id','environment','condition','kind','seed','training_draw','evaluation_draw','scope'],columns='mechanism',values='excess_brier').reset_index()
    for name in ['M2_recalibrated','M3_learned','M4_corrected']:
        gaps[name+'_minus_direct']=gaps[name]-gaps['M1_direct']
    gaps.to_csv(report/'mechanism_advantages.csv',index=False)
    pg=prediction.pivot_table(index=['job_id','environment','kind','regime','theory'],columns='mechanism',values='predicted_risk').reset_index()
    measured=observed.pivot(index='job_id',columns='mechanism',values='observed_risk')
    pg=pg.merge(measured.add_suffix('_observed'),left_on='job_id',right_index=True)
    for mechanism in ['M2_recalibrated','M3_learned','M4_corrected']:
        pg[mechanism+'_advantage_predicted']=pg[mechanism]-pg['M1_direct']
        pg[mechanism+'_advantage_observed']=pg[mechanism+'_observed']-pg['M1_direct_observed']
        pg[mechanism+'_direction_agreement']=np.sign(pg[mechanism+'_advantage_predicted'])==np.sign(pg[mechanism+'_advantage_observed'])
    pg.to_csv(report/'advantage_predictions.csv.gz',index=False)
    study.finish(folder,extra_files=list(report.iterdir()),test_outcomes_not_used_for_response_fitting=True)
