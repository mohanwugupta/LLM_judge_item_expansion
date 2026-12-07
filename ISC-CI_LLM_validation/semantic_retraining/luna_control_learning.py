"""Original ISC control-learning protocol on immutable full-domain feature models."""
from contextlib import chdir
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch

from leuven_expansion import luna_automated_training as native
from leuven_expansion import stage1_collection as io
from . import source_v4 as v4

ROOT=v4.ROOT
SOURCE=v4.VALIDATION/'upstream/IntegratedSemanticsControl'
OUTPUT=v4.VALIDATION/'artifacts/luna_control_learning_20261206_v2'
REPORT=v4.VALIDATION/'reports/luna_control_learning_20261206_v2'
KEYS=['block_type','size_condition','cat_condition']
SEEDS=list(range(4))
MAX_EPOCHS=200  # Safety guard only: a capped fit is NOT a converged result.


def registry():
    r={'human':{s:v4.OLD_RUN/f'training/{native.HUMAN_CONDITION}/seed_{s}/model.pt' for s in SEEDS}}
    r.update({f'v3{version}_{c}':{s:v4.OLD_RUN/f'training/v3{version}_{c}/seed_{s}/model.pt' for s in SEEDS}
              for version in ['', '_1'] for c in 'ABC'})
    r.update({c:{s:v4.OUTPUT/f'training/{c}/seed_{s}/model.pt' for s in SEEDS} for c in v4.registry()})
    r['released']={s:SOURCE/f'models/csc_model_{s}.torch' for s in SEEDS}
    return r


def remap_targets(y,semantic_features):
    if y.shape[1]!=2896 or semantic_features<1:
        raise ValueError('Original size-only training targets required')
    if torch.count_nonzero(y[:,:2541]) or torch.count_nonzero(y[:,2543:]):
        raise ValueError('Only original size outputs may be active')
    out=torch.zeros((len(y),semantic_features+355),dtype=y.dtype,device=y.device)
    out[:,semantic_features:semantic_features+2]=y[:,2541:2543]
    return out


def make_control(models,state,tasks):
    model=models.ISCModel(device='cpu',num_output=state['hub_to_output_weights.weight'].shape[0],num_tasks=tasks)
    # Faithful to the release, including its ineffective freeze and partial bias copy.
    model.load_old_model_weights(state,use_old_size_starting_point=True)
    # Metrics do not affect optimizer updates or RNG; skip their huge full-output forwards.
    model.metrics=[]
    return model


def train_epoch(model,x,y):
    model.train(x,y,epochs=1,batch_size=64)


def size_predictions(model,x,offset):
    with torch.no_grad():
        return torch.cat([model([part[start:start+64] for part in x])[:,offset:offset+2]
                          for start in range(0,len(x[0]),64)])


def condition_contrast(frame,measure):
    means=frame[frame.size_condition=='s_ms'].groupby(['block_type','cat_condition'])[measure].mean()
    a=float(means['blocked','c_ma']-means['blocked','c_ms'])
    b=float(means['interleaved','c_ma']-means['interleaved','c_ms'])
    return dict(blocked=a,interleaved=b,difference=a-b)


def noisy_scores(p,target,generator):
    rt=(p+torch.randn(p.shape,generator=generator)*1.2-target).abs().mean(1)
    choices=p+torch.randn(p.shape,generator=generator)*1.175
    return rt,choices


def statistics_module():
    try:
        import pingouin
    except ModuleNotFoundError:
        # Reuse the already installed, isolated replication dependencies.
        dependency=v4.VALIDATION/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'
        sys.path.append(str(dependency))
        import pingouin
    return pingouin


def _verify(hashes):
    for p,h in hashes.items():
        if io.sha(Path(p))!=h:raise ValueError('Protected source changed: '+p)


def prepare(output=OUTPUT):
    output=Path(output)
    if (output/'protocol.json').exists():
        _verify(json.loads((output/'source_hashes.json').read_text()))
        return json.loads((output/'protocol.json').read_text())
    native.original_models()
    paths=[p for group in registry().values() for p in group.values()]
    paths += [SOURCE/n for n in ['models.py','data.py','analysis.py','Simulations.ipynb',
              'data/leuven_size.csv','data/replication_data.csv','data/rt_rotated_2D_embeddings_and_metadata.csv']]
    paths += [Path(__file__),v4.VALIDATION/'run_luna_control_learning.py']
    hashes={str(p):io.sha(p) for p in paths}
    protocol=dict(version='luna-control-learning-2',date='2026-12-06',
        conditions=list(registry()),semantic_seeds=SEEDS,models=56,
        source='Original Simulations.ipynb cells 13,21-24,28-29,31-37; original data and model methods',
        control_mode='Literal released all-network updates, NOT truly frozen task-only learning',
        transfers='Literal load_old_model_weights including partial bias copy; preserved for every condition',
        adaptation=dict(epochs=5,contexts=2,split_half_draws_per_logged_point=1000),
        behavior=dict(contexts=5,distractor_strength=.975,target_strength=1,criterion=.18,
                      safety_cap=MAX_EPOCHS,noise_repeats=71,rt_noise=1.2,choice_noise=1.175),
        scoring='Exact two size outputs at n_semantic and n_semantic+1; remaining targets zero, full-output BCE preserved',
        noise='Independent Gaussian output noise, no clipping; sample only the two scored outputs (identical marginal law, not full-width RNG replay)',
        seed_design='One paired control initialization seed 20261206+s per independent semantic seed; 71 draws are not independently trained models',
        human='Original exclusions; log RT correct trials only; accuracy all retained non-random trials; aggregate original 8 condition cells',
        experiment2='Original size-vector orthogonality plus separate released RoundThings human geometry; no fabricated cross-inventory item match',
        no_threshold_tuning=True,no_paid_calls=True,no_isc_ci=True)
    output.mkdir(parents=True,exist_ok=True)
    io.freeze(output/'protocol.json',protocol);io.freeze(output/'source_hashes.json',hashes)
    io.atomic_json(output/'status.json',dict(stage='prepared',complete=False))
    return protocol


def _load(models,path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['item_input_to_hub_weights.weight'].shape!=(64,350) or state['context_input_to_task_context_rep_weights.weight'].shape!=(16,36):
        raise ValueError('Expected original 350-object/36-task model')
    if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite checkpoint')
    model=models.ISCModel(device='cpu',num_output=state['hub_to_output_weights.weight'].shape[0])
    model.load_state_dict(state)
    return model,state


def _stimuli(x,metadata):
    rows=[]
    for i,(obj,cue) in enumerate(zip(x[0].numpy(),x[1].numpy())):
        idx=np.flatnonzero(obj);target=int(idx[np.argmax(obj[idx])]);distractor=int(idx[np.argmin(obj[idx])])
        rows.append(dict(item=i,target_index=target,distractor_index=distractor,
                         target=metadata.iloc[target]['name'],distractor=metadata.iloc[distractor]['name'],cue=int(cue.argmax())))
    return pd.DataFrame(rows)


def _size_geometry(model,analysis,indices,draws):
    with torch.no_grad():reps=model.get_context_dependent_reps()[-3]
    a,b=analysis.cosine_splithalf(*(reps[i] for i in indices),n_sims=draws)
    return dict(within=float(a.mean()),across=float(b.mean()),difference=float((a-b).mean()),
                split_half_directional_fraction=float((a>b).mean()))


def _run_one(models,data,analysis,base,state,kind,folder,seed):
    folder.mkdir(parents=True,exist_ok=True)
    np.random.seed(20261206+seed);torch.manual_seed(20261206+seed)
    offset=state['hub_to_output_weights.weight'].shape[0]-355
    tasks=5 if kind=='behavior' else 2
    model=make_control(models,state,tasks)
    if kind=='behavior':
        x,original,sizes,categories,random,blocks=data.make_behavioral_experiment_training_data(distractor_strength=.975)
    else:
        x,original,*_=data.make_full_distractor_training_data()
        if kind=='interleaved':x[1][:,0]=0;x[1][:,1]=1
    y=remap_targets(original,offset)
    curves=[];start=time.monotonic();epoch=0
    def record():
        p=size_predictions(model,x,offset);error=(p-y[:,offset:offset+2]).abs().mean(1)
        return p,error
    p,error=record()
    if kind!='behavior':metric=models.SizeOrthogonalityMetric()
    while (float(error.mean())>.18 and epoch<MAX_EPOCHS) if kind=='behavior' else epoch<5:
        if kind!='behavior':metric(None,None,model)
        train_epoch(model,x,y);epoch+=1
        if kind!='behavior':metric(None,None,model)
        p,error=record()
        row=dict(epoch=epoch,mean_size_error=float(error.mean()),elapsed_seconds=time.monotonic()-start)
        curves.append(row);pd.DataFrame(curves).to_csv(folder/'training_progress.csv',index=False)
        if epoch%5==0 or epoch==1:print(json.dumps(dict(kind=kind,seed=seed,**row)),flush=True)
    torch.save(model.state_dict(),folder/'model.pt')
    pd.DataFrame(dict(item=np.arange(len(p)),small=p[:,0].numpy(),large=p[:,1].numpy(),
        rt=error.numpy(),error=1-((p[:,0]>p[:,1])==y[:,offset]).float().numpy())).to_csv(folder/'native_predictions.csv',index=False)
    if kind=='behavior':
        metadata=pd.read_csv('data/leuven_size.csv');stimuli=_stimuli(x,metadata)
        stimuli['size_condition']=sizes;stimuli['cat_condition']=categories
        stimuli['rand_condition']=random;stimuli['block_type']=blocks
        stimuli.to_csv(folder/'stimuli.csv',index=False)
        rows=[]
        # Cell29 uses two independent noisy forwards and never clips outputs.
        generator=torch.Generator().manual_seed(20261306+seed)
        for repetition in range(71):
            rt,choices=noisy_scores(p,y[:,offset:offset+2],generator)
            frame=stimuli.copy();frame['repeat']=repetition;frame['rt']=rt.numpy()
            frame['error']=1-((choices[:,0]>choices[:,1])==y[:,offset]).float().numpy()
            rows.append(frame)
        pd.concat(rows,ignore_index=True).to_csv(folder/'noisy_predictions.csv.gz',index=False)
    else:
        pd.DataFrame(metric.values).to_csv(folder/'orthogonality_curve.csv',index=False)
    changed=[k for k,v in model.state_dict().items() if not k.startswith('context_input') and not torch.equal(v,state[k])]
    record=dict(kind=kind,seed=seed,epochs=epoch,mean_size_error=float(error.mean()),
        criterion_reached=bool(float(error.mean())<=.18),capped=bool(kind=='behavior' and epoch>=MAX_EPOCHS and float(error.mean())>.18),
        elapsed_seconds=time.monotonic()-start,non_task_tensors_changed=changed,
        files={p.name:io.sha(p) for p in folder.iterdir() if p.is_file() and p.name!='complete.json'})
    io.freeze(folder/'complete.json',record)
    return record


def run(output=OUTPUT):
    output=Path(output);prepare(output)
    with io.lock(output/'experiments'):
        models=native.original_models();data=sys.modules['data'];analysis=sys.modules['analysis']
        torch.set_num_threads(1)
        results=[]
        with chdir(SOURCE):
            indices=[data.get_item_indices_by_category_and_size(c,s)
                     for c in [['bird','fish','mammal','reptile'],['instrument']] for s in ['small','large']]
            for condition,paths in registry().items():
                for seed,path in paths.items():
                    base,state=_load(models,path)
                    geometry=output/'experiments'/condition/f'seed_{seed}'/'geometry.json'
                    if not geometry.exists():
                        np.random.seed(20261206+seed)
                        io.freeze(geometry,_size_geometry(base,analysis,indices,10000))
                    for kind in ['behavior','blocked','interleaved']:
                        folder=geometry.parent/kind;done=folder/'complete.json'
                        if done.exists():
                            record=json.loads(done.read_text())
                            _verify({str(folder/n):h for n,h in record['files'].items()})
                        else:
                            io.atomic_json(output/'status.json',dict(stage='control_learning',condition=condition,
                                seed=seed,kind=kind,completed_fits=len(results),expected_fits=168,complete=False))
                            print(json.dumps(dict(condition=condition,seed=seed,kind=kind,stage='start')),flush=True)
                            record=_run_one(models,data,analysis,base,state,kind,folder,seed)
                        results.append(dict(condition=condition,**record))
                    del base,state
        _verify(json.loads((output/'source_hashes.json').read_text()))
        io.atomic_json(output/'training_summary.json',results)
        io.atomic_json(output/'status.json',dict(stage='trained',complete=False,fits=len(results)))
    return results


def _cv_error(x,y):
    predictions=[]
    for i in range(len(x)):
        mask=np.arange(len(x))!=i
        design=np.column_stack([np.ones(mask.sum()),x[mask]])
        coef=np.linalg.lstsq(design,y[mask],rcond=None)[0]
        predictions.append(coef[0]+coef[1]*x[i])
    return float(np.sqrt(np.mean((np.array(predictions)-y)**2)))


def compare(output=OUTPUT,destination=REPORT):
    output,destination=Path(output),Path(destination)
    if destination.exists():raise ValueError('Preserve previous report; choose a new version')
    _verify(json.loads((output/'source_hashes.json').read_text()))
    models=native.original_models();data=sys.modules['data']
    with chdir(SOURCE):human=data.load_behavioral_data()
    human=human[(human.participant_type!='random')&(human.block_type_agg!='random')].copy()
    human['block_type']=human.block_type_agg;human['error']=1-human.correct;human['log_rt']=np.log(human.rt)
    destination.mkdir(parents=True)
    human.to_csv(destination/'human_retained_trials.csv.gz',index=False)
    pg=statistics_module()
    anova_dir=destination/'original_statistics';anova_dir.mkdir()
    cells=[];geometry=[];curves=[];stats=[];contrast_rows=[]
    for condition,paths in registry().items():
        for seed in paths:
            folder=output/'experiments'/condition/f'seed_{seed}'
            geometry.append(dict(condition=condition,seed=seed,**json.loads((folder/'geometry.json').read_text())))
            for kind in ['blocked','interleaved']:
                f=pd.read_csv(folder/kind/'orthogonality_curve.csv');f['condition']=condition;f['seed']=seed;f['kind']=kind
                # Two original logs per call: retain literal logs, label actual time too.
                f['epoch']=((f.x+1)//2).astype(int);curves.append(f)
            done=json.loads((folder/'behavior/complete.json').read_text())
            preds=pd.read_csv(folder/'behavior/noisy_predictions.csv.gz')
            for measure in ['rt','error']:
                for block in ['blocked','interleaved']:
                    pg.rm_anova(data=preds[preds.block_type==block],dv=measure,
                        within=['size_condition','cat_condition'],subject='repeat',detailed=True,effsize='n2').to_csv(
                        anova_dir/f'{condition}_seed{seed}_{measure}_{block}.csv',index=False)
            agg=preds[preds.block_type!='random'].groupby(KEYS)[['rt','error']].mean()
            cell=agg.reset_index();cell['condition']=condition;cell['seed']=seed
            cell['converged']=done['criterion_reached'];cells.append(cell)
            for measure,hmeasure in [('rt','log_rt'),('error','error')]:
                h=human[human.correct==1] if measure=='rt' else human
                participants=h.groupby(['participant']+KEYS)[hmeasure].mean().unstack(KEYS)
                participants=participants.reindex(columns=agg.index)
                if participants.isna().any().any():raise ValueError('Missing original human condition cells')
                y=participants.mean().to_numpy();x=agg[measure].to_numpy()
                stats.append(dict(condition=condition,seed=seed,measure=measure,converged=done['criterion_reached'],
                    pearson=float(pearsonr(x,y).statistic),spearman=float(spearmanr(x,y).statistic),
                    leave_one_cell_out_rmse=_cv_error(x,y),cells=len(x),human_participants=len(participants)))
                contrast=condition_contrast(agg.reset_index(),measure)
                contrast_rows.append(dict(condition=condition,seed=seed,measure=measure,**contrast,
                    standardized_difference=contrast['difference']/float(agg[measure].std(ddof=0))))
    cells=pd.concat(cells,ignore_index=True);stats=pd.DataFrame(stats);contrasts=pd.DataFrame(contrast_rows)
    cells.to_csv(destination/'model_condition_predictions.csv',index=False)
    stats.to_csv(destination/'human_agreement_per_seed.csv',index=False)
    contrasts.to_csv(destination/'original_interference_effects.csv',index=False)
    pd.DataFrame(geometry).to_csv(destination/'experiment2_size_geometry.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(destination/'control_learning_curves.csv',index=False)
    summaries=[];rng=np.random.default_rng(20261206)
    # Crossed participant/semantic-seed intervals; condition cells are a fixed factorial design.
    for condition,part in cells.groupby('condition',sort=False):
        for measure,hmeasure in [('rt','log_rt'),('error','error')]:
            h=human[human.correct==1] if measure=='rt' else human
            hm=h.groupby(['participant']+KEYS)[hmeasure].mean().unstack(KEYS)
            pivot=part.pivot(index='seed',columns=KEYS,values=measure)
            hm=hm.reindex(columns=pivot.columns).to_numpy();x=pivot.to_numpy()
            draws=[]
            for _ in range(2000):
                xx=x[rng.integers(0,len(x),len(x))].mean(0)
                yy=hm[rng.integers(0,len(hm),len(hm))].mean(0)
                draws.append([pearsonr(xx,yy).statistic,spearmanr(xx,yy).statistic,_cv_error(xx,yy)])
            draws=np.asarray(draws)
            row=dict(condition=condition,measure=measure,seeds=len(x),converged_seeds=int(part.groupby('seed').converged.first().sum()),
                pearson=float(pearsonr(x.mean(0),hm.mean(0)).statistic),
                spearman=float(spearmanr(x.mean(0),hm.mean(0)).statistic),
                leave_one_cell_out_rmse=_cv_error(x.mean(0),hm.mean(0)))
            for i,key in enumerate(['pearson','spearman','leave_one_cell_out_rmse']):
                row[key+'_low'],row[key+'_high']=np.quantile(draws[:,i],[.025,.975])
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(destination/'summary.csv',index=False)
    human_effects=[];reliability=[]
    for measure,hmeasure in [('rt','log_rt'),('error','error')]:
        h=human[human.correct==1] if measure=='rt' else human
        f=h.groupby(['participant']+KEYS)[hmeasure].mean().reset_index()
        for block in ['blocked','interleaved']:
            pg.rm_anova(data=f[f.block_type==block],dv=hmeasure,
                within=['size_condition','cat_condition'],subject='participant',detailed=True,effsize='n2').to_csv(
                anova_dir/f'human_{measure}_{block}.csv',index=False)
        for subject,p in f.groupby('participant'):
            contrast=condition_contrast(p,hmeasure)
            human_effects.append(dict(participant=subject,measure=measure,**contrast,
                standardized_difference=contrast['difference']/float(p[hmeasure].std(ddof=0))))
        matrix=f.pivot(index='participant',columns=KEYS,values=hmeasure).to_numpy()
        if not np.isfinite(matrix).all():raise ValueError('Incomplete reliability matrix')
        for draw in range(1000):
            idx=rng.permutation(len(matrix));middle=len(idx)//2
            r=float(pearsonr(matrix[idx[:middle]].mean(0),matrix[idx[middle:]].mean(0)).statistic)
            reliability.append(dict(measure=measure,draw=draw,split_half_r=r,spearman_brown=2*r/(1+r)))
    pd.DataFrame(human_effects).to_csv(destination/'human_interference_effects.csv',index=False)
    pd.DataFrame(reliability).to_csv(destination/'human_condition_profile_reliability.csv',index=False)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    round_data=pd.read_csv(SOURCE/'data/rt_rotated_2D_embeddings_and_metadata.csv')
    round_results=[]
    for context,axis in [('kind','knd1'),('size','sz1')]:
        x=round_data[[axis]].values;y=(round_data.Domain=='Plant').astype(int)
        round_results.append(dict(context=context,objects=len(x),size_abs_r=abs(float(pearsonr(x[:,0],np.log(round_data.MnDiam)).statistic)),
            original_in_sample_domain_auc=roc_auc_score(y,LogisticRegression().fit(x,y).predict_proba(x)[:,1])))
    pd.DataFrame(round_results).to_csv(destination/'experiment2_original_human_geometry.csv',index=False)
    _figures(destination)
    lines=['# Luna ISC Control Learning: Experiments 2 and 3','',
        'Literal released control-learning implementation: all-network updates, not a task-only frozen architecture.',
        'Original stimuli, .975 distractor, full-output BCE, five adaptation epochs; Experiment 3 stops at .18 size MAE with a 200-epoch safety guard.',
        'Capped fits remain marked nonconverged and are descriptive only. Four independent semantic seeds per condition; 71 noisy repeats per fit are not independent models.',
        '', '## Human Agreement','',
        'Correlations use the original eight blocked/interleaved x size-match x category-match cells. Human log RT uses correct trials only; human error uses all retained non-random trials.',
        'Intervals resample human participants and semantic seeds independently, not eight factorial cells. Scale-mapping error is leave-one-cell-out, never resubstitution.',
        'Original repeated-measures ANOVAs are saved separately for each semantic seed; their 71 noise draws describe simulated output variability, not semantic-model replication.',
        'Noise is sampled only for scored size outputs with the same marginal law as original full-width output noise. Exact historical RNG trajectories are not claimed.',
        '', '| Condition | Converged seeds | RT Pearson [95% CI] | Error Pearson [95% CI] |',
        '|---|---:|---:|---:|']
    summary=pd.DataFrame(summaries)
    for c in registry():
        a=summary[(summary.condition==c)&(summary.measure=='rt')].iloc[0]
        b=summary[(summary.condition==c)&(summary.measure=='error')].iloc[0]
        lines.append(f'| {c} | {a.converged_seeds}/4 | {a.pearson:.3f} [{a.pearson_low:.3f}, {a.pearson_high:.3f}] | {b.pearson:.3f} [{b.pearson_low:.3f}, {b.pearson_high:.3f}] |')
    lines += ['', '## Scope and Limitations','',
        'Experiment 2 RoundThings human embeddings concern a different object inventory. Original size-vector split-half cosine distances are reported separately; no invented item correspondences or cross-inventory correlation.',
        'Human condition-profile split-half reliability is supplied, not a universal item-level noise ceiling. The original RoundThings domain AUC is explicitly in-sample, not a predictive validation result.',
        'Interference figures standardize effects by each profile standard deviation because model MAE and human log RT are not the same physical scale; raw original effects remain in the tables.',
        'The released all-network transfer and partial task-bias assignment are retained consistently. Corrected frozen-control experiments are not mixed with these primary results.',
        'V4 here is source-only applicability pruning, not full atomic completion. Both frozen thresholds are retained; no human results tune feature judgments or training.',
        'No additional semantic pretraining, labels, paid calls, or ISC-CI experiments were performed.']
    (destination/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    _verify(json.loads((output/'source_hashes.json').read_text()))
    io.freeze(destination/'manifest.json',dict(complete=True,source_protocol_sha256=io.sha(output/'protocol.json'),
        output_hashes={str(p.relative_to(destination)):io.sha(p) for p in destination.rglob('*') if p.is_file()}))
    io.atomic_json(output/'status.json',dict(stage='complete',complete=True,fits=168,report=str(destination)))
    return summaries


def _figures(destination):
    # Import base scientific stack before adding isolated plotting dependencies.
    import scipy
    path=Path('/private/tmp/iscci-compression-deps-20261201')
    if path.exists():sys.path.insert(0,str(path))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=pd.read_csv(destination/'summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,8),layout='constrained')
    for ax,measure in zip(axes,['rt','error']):
        f=s[s.measure==measure].set_index('condition').reindex(list(registry()))
        y=np.arange(len(f));ax.errorbar(f.pearson,y,xerr=np.array([f.pearson-f.pearson_low,f.pearson_high-f.pearson]),fmt='o',color='#216c70',capsize=3)
        ax.set_yticks(y,f.index);ax.invert_yaxis();ax.axvline(0,color='.6',linewidth=.6)
        ax.set_xlabel('Human condition-cell Pearson r');ax.set_title('Log RT' if measure=='rt' else 'Error rate')
    fig.savefig(destination/'human_agreement.png',dpi=180);fig.savefig(destination/'human_agreement.pdf');plt.close(fig)
    effects=pd.read_csv(destination/'original_interference_effects.csv');h=pd.read_csv(destination/'human_interference_effects.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,8),layout='constrained')
    for ax,measure in zip(axes,['rt','error']):
        for i,c in enumerate(registry()):
            f=effects[(effects.condition==c)&(effects.measure==measure)]
            ax.scatter(f.standardized_difference,np.full(len(f),i),s=20,color='#b65044')
        ax.axvline(h[h.measure==measure].standardized_difference.mean(),label='Human mean',color='#216c70')
        ax.axvline(0,color='.6',linewidth=.6);ax.set_yticks(range(len(registry())),list(registry()));ax.invert_yaxis()
        ax.set_title(measure);ax.set_xlabel('Standardized blocked minus interleaved interference');ax.legend()
    fig.savefig(destination/'interference_effects.png',dpi=180);fig.savefig(destination/'interference_effects.pdf');plt.close(fig)

