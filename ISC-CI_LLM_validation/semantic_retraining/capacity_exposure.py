"""Isolated, resumable single-seed capacity x exposure pilot; frozen native losses."""
import argparse
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from iscci_validation.dataio import set_random_seed, matrix_sha256
from iscci_validation.modeling import CICOModel, initialize_model
from iscci_validation.training import save_checkpoint, load_trained_model
from .rare_feature_sensitivity import RareFeatureDataset
from .transfer_embeddings import frozen_embedding, load_context
from . import full_domain40 as parent

ROOT=parent.ROOT
CONFIG=ROOT/'configs/capacity_exposure.json'


def config():
    c=json.loads(CONFIG.read_text())
    if (c['seed'],c['widths'],c['epochs'],c['expected_features'])!=(0,[128,512],[400,1600],12434):
        raise ValueError('Only the authorized single-seed factorial pilot may run')
    return c


def locations():
    c=config();return ROOT/c['output_directory'],ROOT/c['report_directory']


def initialize(embedding,features,seed,width):
    if width==128:return initialize_model(features,embedding,seed)
    torch.manual_seed(seed)
    model=CICOModel(len(embedding),features,embedding.shape[1],width,width)
    with torch.no_grad():model.input_to_independent.weight.copy_(embedding)
    model.input_to_independent.weight.requires_grad_(False)
    return model


def _signature(matrix,embedding,seed,width,episodes,batch_size,lr,weight):
    from .provenance import digest
    return dict(matrix=matrix_sha256(matrix),objects=list(matrix.index),features=list(matrix.columns),
        embedding=digest(embedding.tolist()),seed=seed,width=width,episodes=episodes,
        batch_size=batch_size,learning_rate=lr,task_loss_weight=weight)


def _rng():
    return dict(numpy=np.random.get_state(),torch=torch.get_rng_state(),python=random.getstate())


def _set_rng(state):
    np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);random.setstate(state['python'])


def _atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.temporary')
    torch.save(value,temporary);os.replace(temporary,path)


def restore(path,matrix,embedding,seed,width):
    path=Path(path)
    manifest=path.parent/'manifest.json'
    if manifest.exists():
        expected=json.loads(manifest.read_text())['files'].get(path.name)
        if expected!=parent.io.sha(path):raise ValueError('Saved training-state hash changed')
    state=torch.load(path,map_location='cpu',weights_only=False)
    sig=state['signature']
    expected=_signature(matrix,embedding,seed,width,sig['episodes'],sig['batch_size'],sig['learning_rate'],sig['task_loss_weight'])
    if sig!=expected:raise ValueError('Training state identity/settings mismatch')
    model=initialize(embedding,matrix.shape[1],seed,width);model.load_state_dict(state['model'])
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Frozen embedding changed')
    return model,state


def fit(matrix,embedding,seed,width,epochs,episodes=1024,batch_size=128,lr=.001,weight=.5,
        directory=None,milestones=(),resume=None,epoch_hook=None):
    """Same native update order; epoch snapshots additionally retain Adam and RNG."""
    set_random_seed(seed)
    model=initialize(embedding,matrix.shape[1],seed,width)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    dataset=RareFeatureDataset(matrix,n_sequences=episodes,n_shot=(1,2))
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0)
    signature=_signature(matrix,embedding,seed,width,episodes,batch_size,lr,weight)
    rows=[];start=0
    if resume:
        model,state=restore(resume,matrix,embedding,seed,width)
        if state['signature']!=signature:raise ValueError('Resume settings changed')
        optimizer=torch.optim.Adam(model.parameters(),lr=lr);optimizer.load_state_dict(state['optimizer'])
        rows=state['metrics'];start=state['epoch'];dataset.sampling_stats.update(state['sampling_counts'])
        _set_rng(state['rng'])
    began=time.perf_counter();model.train()
    for epoch in range(start,epochs):
        for batch_index,batch in enumerate(loader):
            sx=batch['support_x'].long();sy=batch['support_y'].float();sc=batch['support_c'].long()
            qx=batch['query_x'].long();qy=batch['query_y'].float()
            tl,sl,ql,tp,sp,qp=model.losses(sx,sy,sc,qx,qy)
            feature_loss=sl+ql;loss=weight*tl+(1-weight)*feature_loss
            optimizer.zero_grad();loss.backward();optimizer.step()
            with torch.no_grad():
                rows.append(dict(epoch=epoch,batch_idx=batch_index,
                    task_acc=float((tp.argmax(-1)==sc[:,0]).float().mean()),
                    support_ft_acc=float(((sp>0)==sy.bool()).float().mean()),
                    query_ft_acc=float(((qp>0)==qy.bool()).float().mean()),
                    task_loss=float(tl),support_ft_loss=float(sl),query_ft_loss=float(ql),loss=float(loss)))
        current=epoch+1
        if directory and current in milestones:
            dest=Path(directory)/f'epoch_{current:04d}';dest.mkdir(parents=True,exist_ok=True)
            state=dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
                rng=_rng(),epoch=current,metrics=rows,sampling_counts=dataset.sampling_stats)
            _atomic_torch(dest/'training_state.pt',state)
            save_checkpoint(dest/'checkpoint.pt',model,matrix,f'd{width}_e{current:04d}',seed,current,
                dict(epochs=current,episodes_per_epoch=episodes,batch_size=batch_size,learning_rate=lr,
                     task_loss_weight=weight,support_sizes=[1,2],freeze_semantic_embedding=True),
                dict(exploratory_single_seed=True,sampler='RareFeatureDataset',width=width))
            pd.DataFrame(rows).to_csv(dest/'training_metrics.csv',index=False)
            parent.io.freeze(dest/'manifest.json',dict(epoch=current,width=width,seed=seed,
                files={p.name:parent.io.sha(p) for p in dest.iterdir() if p.is_file()}))
        if current%25==0 or current==epochs:
            print(json.dumps(dict(stage='train',width=width,epoch=current,epochs=epochs,
                elapsed_seconds=time.perf_counter()-began,loss=rows[-1]['loss'])),flush=True)
        if epoch_hook:epoch_hook(current,model,pd.DataFrame(rows))
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Embedding drift')
    return model,pd.DataFrame(rows)


def frozen_inputs():
    c=config();old=ROOT/c['parent'];registry=json.loads((old/'model_registry.json').read_text())
    record=next(r for r in registry['models'] if r['condition']==c['condition'] and r['seed']==c['seed'])
    matrix=pd.read_csv(old/'data_matrices'/f"{c['condition']}.csv",index_col=0).astype(np.int8)
    if matrix.shape!=(293,c['expected_features']) or matrix.sum(0).eq(0).any():raise ValueError('Wrong unfiltered matrix')
    embedding=frozen_embedding(np.load(record['embedding']),registry['object_names'],list(matrix.index))
    directory=old/'models'/c['condition']/f"seed_{c['seed']}"
    model,_,_=load_context(directory,matrix,embedding,expected_identity=dict(semantic_source=c['condition'],context_source=c['condition'],seed=c['seed']))
    return matrix,embedding,model,directory


def prepare():
    output,_=locations();matrix,embedding,model,baseline=frozen_inputs()
    c=config();old=ROOT/c['parent'];oldreport=ROOT/c['parent_report']
    paths=[CONFIG,Path(__file__),ROOT/'run_capacity_exposure.py',
        ROOT/'semantic_retraining/rare_feature_sensitivity.py',ROOT/'iscci_validation/training.py',
        ROOT/'iscci_validation/modeling.py',ROOT/'iscci_validation/dataio.py',
        old/'data_matrices'/f"{c['condition']}.csv",old/'model_registry.json',baseline/'checkpoint.pt',
        baseline/'manifest.json',baseline/'training_metrics.csv',oldreport/'all_behavior_items.csv.gz',
        oldreport/'evaluation_probes.npz',oldreport/'input_and_semantic_geometry.csv',
        oldreport/'model_outputs'/f"{c['condition']}_seed0.npz",
        oldreport/'model_outputs/released_seed0.npz',ROOT/c['evaluation_protocol']]
    record=next(r for r in json.loads((old/'model_registry.json').read_text())['models'] if r['condition']==c['condition'] and r['seed']==c['seed'])
    paths.append(Path(record['embedding']))
    from iscci_validation.behavior import TASK_FILES
    paths += [parent.UPSTREAM/'data'/n for n in TASK_FILES.values()]
    paths += [parent.UPSTREAM/'data/leuven_dataset/leuven_singular_to_plural.csv']
    sources={str(p):parent.io.sha(p) for p in paths}
    output.mkdir(parents=True,exist_ok=True)
    parent.io.freeze(output/'source_hashes.json',sources)
    parent.io.freeze(output/'protocol.json',dict(config=c,baseline=str(baseline),
        source_matrix_sha256=matrix_sha256(matrix),input_shape=list(matrix.shape),
        original_sampler='Unchanged capped singleton sampler from completed no-prevalence run',
        original_support_padding='Unchanged zero embedding, always2 slots',
        training_reuse='Replay128 through400 because original Adam/RNG absent; require exact weight and metric parity before continuing.512/400 is a prefix of512/1600.',
        uncertainty='Single seed only; bootstrap intervals reflect human items, not between-seed uncertainty',
        feature_diagnostic='Fixed local-RNG one- and requested-two-shot contexts per feature; held-out real queries exclude support and padding. Singleton query recall undefined, not zero.',
        no_retraining_isc=True,no_paid_calls=True,no_coordinate_alignment=True))
    return matrix,embedding,model,baseline


def verify():
    out,_=locations();parent._verify(json.loads((out/'source_hashes.json').read_text()))


def feature_probe_plan(matrix,seed):
    rng=np.random.default_rng(seed);plan=[];n=len(matrix)
    for j in range(matrix.shape[1]):
        positives=np.flatnonzero(matrix.iloc[:,j].values)
        selected=rng.permutation(positives)[:2].tolist()
        for requested in [1,2]:
            real=selected[:requested];support=real+[n]*(2-len(real))
            plan.append(dict(feature_index=j,requested=requested,actual=len(real),support=support,prevalence=len(positives)))
    return plan


def feature_predictions(model,matrix,plan,batch_size=32):
    n=len(matrix);truth=matrix.to_numpy(dtype=bool);rows=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(plan),batch_size):
            part=plan[start:start+batch_size];support=torch.tensor([r['support'] for r in part])
            context=model.get_context_rep(support)
            pred=model.get_ft_output(torch.arange(n).expand(len(part),-1),context).squeeze(-1).gt(0).numpy()
            task=model.context_to_task_output(context).argmax(-1).numpy()
            for i,r in enumerate(part):
                j=r['feature_index'];real=np.asarray([v for v in r['support'] if v<n],dtype=int)
                query=np.ones(n,dtype=bool);query[real]=False
                row={k:v for k,v in r.items() if k!='support'};row['feature']=str(matrix.columns[j]);row['task_correct']=int(task[i]==j)
                for name,indices in [('support',real),('query',np.flatnonzero(query))]:
                    a=pred[i,indices];b=truth[indices,j]
                    for key,mask in [('tp',a&b),('fp',a&~b),('fn',~a&b),('tn',~a&~b)]:row[name+'_'+key]=int(mask.sum())
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_features(frame):
    rows=[]
    groups={'singleton':frame.prevalence.eq(1),'2-3':frame.prevalence.between(2,3),
        '4-7':frame.prevalence.between(4,7),'8+':frame.prevalence.ge(8),
        'shared>=2':frame.prevalence.ge(2),'original_eligible>=4':frame.prevalence.ge(4)}
    for stratum,mask in groups.items():
        for requested,part in frame[mask].groupby('requested'):
            for location in ['support','query']:
                tp,fp,fn,tn=[int(part[location+'_'+k].sum()) for k in ['tp','fp','fn','tn']]
                rows.append(dict(stratum=stratum,requested=requested,location=location,features=len(part),
                    tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else np.nan,
                    recall=tp/(tp+fn) if tp+fn else np.nan,
                    macro_precision=(part[location+'_tp']/(part[location+'_tp']+part[location+'_fp']).replace(0,np.nan)).mean(),
                    macro_recall=(part[location+'_tp']/(part[location+'_tp']+part[location+'_fn']).replace(0,np.nan)).mean(),
                    task_accuracy=part.task_correct.mean()))
    return pd.DataFrame(rows)


def profile_worker(width):
    from iscci_validation import training
    matrix,embedding,_,_=frozen_inputs();out,_=locations();epochs=config()['profile_epochs']
    torch.set_num_threads(1);start=time.perf_counter()
    model,metrics=fit(matrix,embedding,0,width,epochs,directory=out/f'profile/d{width}',milestones=[epochs])
    elapsed=time.perf_counter()-start
    with patch.object(training,'CICODataset',RareFeatureDataset),patch.object(training,'initialize_model',lambda f,e,s:initialize(e,f,s,width)):
        reference,expected,_=training.train_model(matrix,embedding,0,epochs,1024,128,.001,.5)
    exact=all(torch.equal(v,reference.state_dict()[k]) for k,v in model.state_dict().items())
    pd.testing.assert_frame_equal(metrics,expected)
    if not exact:raise ValueError('Profile native-loop prefix mismatch')
    # Include the two-model parity check in peak RSS: a conservative launch bound.
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    result=dict(width=width,epochs=epochs,elapsed_seconds=elapsed,seconds_per_epoch=elapsed/epochs,
        estimated1600_seconds=elapsed/epochs*1600,conservative1600_seconds=elapsed/epochs*1600*1.5,
        peak_rss_bytes=peak,parameters=sum(p.numel() for p in model.parameters()),native_loop_prefix_exact=True)
    parent.io.freeze(out/f'profile/d{width}/profile.json',result)
    print(json.dumps(result),flush=True)


def profile():
    prepare();out,_=locations()
    for width in config()['widths']:
        path=out/f'profile/d{width}/profile.json'
        if not path.exists():subprocess.run([sys.executable,str(ROOT/'run_capacity_exposure.py'),'--stage','profile-worker','--width',str(width)],check=True)
    records=[json.loads((out/f'profile/d{w}/profile.json').read_text()) for w in config()['widths']]
    cfg=config();seconds=sum(r['conservative1600_seconds'] for r in records);peak=max(r['peak_rss_bytes'] for r in records)
    passed=seconds<cfg['maximum_projected_training_hours']*3600 and peak<cfg['maximum_profile_peak_gib']*1024**3
    parent.io.freeze(out/'profile/gate.json',dict(passed=passed,records=records,conservative_total_training_seconds=seconds,peak_rss_bytes=peak,
        excludes='Human evaluation/diagnostics runtime; sequential fits, not concurrent512 models'))
    if not passed:raise ValueError('Profile exceeds conservative resource limits; do not launch longer fits')
    verify()


def train():
    matrix,embedding,baseline,old=prepare();out,_=locations();cfg=config();torch.set_num_threads(1)
    if not json.loads((out/'profile/gate.json').read_text())['passed']:raise ValueError('Profile gate required')
    for width in cfg['widths']:
        directory=out/f'training/d{width}';completed=sorted(directory.glob('epoch_*/training_state.pt'))
        resume=completed[-1] if completed else None
        gate=out/'training_prefix_parity.json'
        if width==512 and not gate.exists():raise ValueError('128/400 baseline parity required first')
        def hook(epoch,model,metrics):
            parent.io.atomic_json(out/'status.json',dict(complete=False,stage='training',width=width,epoch=epoch,target_epochs=1600))
            if width==128 and epoch==400:
                exact=all(torch.equal(v,baseline.state_dict()[k]) for k,v in model.state_dict().items())
                expected=pd.read_csv(old/'training_metrics.csv')
                numeric=np.allclose(metrics.values,expected.values,rtol=0,atol=1e-12)
                if not exact or not numeric:raise ValueError('Full400-epoch prefix differs from existing baseline; stop before extension')
                parent.io.freeze(gate,dict(passed=True,all_weights_bitwise_equal=True,metrics_maximum_absolute_error=float(np.max(np.abs(metrics.values-expected.values))),
                    baseline_sha256=parent.io.sha(old/'checkpoint.pt'),replayed400_sha256=parent.io.sha(directory/'epoch_0400/checkpoint.pt')))
        if resume and width==128:
            replay,_=load_trained_model(directory/'epoch_0400/checkpoint.pt') if (directory/'epoch_0400/checkpoint.pt').exists() else (None,None)
            if replay is not None:
                hook(400,replay,pd.read_csv(directory/'epoch_0400/training_metrics.csv'))
        fit(matrix,embedding,0,width,1600,directory=directory,milestones=cfg['milestones'],resume=resume,epoch_hook=hook)
    verify();parent.io.atomic_json(out/'status.json',dict(stage='trained',complete=False,trajectories=2,cells=4))


def evaluate(workers=2):
    from run_human_behavior_validation import run_predictions
    from iscci_validation.behavior import load_tasks
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.evaluation import evaluate_model,compare_evaluations
    from .human_evaluation import _statistics_table
    from summarize_full_domain40 import phenomena_by_model
    matrix,embedding,_,old=prepare();out,report=locations();cfg=config();torch.set_num_threads(1)
    marker=report/'manifest.json'
    if marker.exists():parent._verify(json.loads(marker.read_text())['files']);return
    report.mkdir(parents=True,exist_ok=True)
    settings=json.loads((ROOT/cfg['evaluation_protocol']).read_text());tasks=load_tasks(parent.UPSTREAM/'data')
    oldreport=ROOT/cfg['parent_report'];probes=dict(np.load(oldreport/'evaluation_probes.npz'))
    baseline_ev=dict(np.load(oldreport/'model_outputs'/f"{cfg['condition']}_seed0.npz"))
    released_ev=dict(np.load(oldreport/'model_outputs/released_seed0.npz'))
    plan=feature_probe_plan(matrix,cfg['feature_probe_seed']);parent.io.freeze(out/'feature_probe_plan.json',plan)
    names=list(matrix.index);predictions=[];features=[];geometry=[];checks=[];cells=[]
    for width in cfg['widths']:
        for epoch in cfg['human_evaluation_epochs']:
            label=f'd{width}_e{epoch:04d}';directory=out/f'training/d{width}/epoch_{epoch:04d}'
            model,_=load_trained_model(directory/'checkpoint.pt')
            if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Evaluation embedding changed')
            print(json.dumps(dict(stage='evaluate',width=width,epoch=epoch)),flush=True)
            parent.io.atomic_json(out/'status.json',dict(stage='evaluating',width=width,epoch=epoch,complete=False))
            check=item_fidelity(model,tasks,names,parent.UPSTREAM,1e-5)
            if not check.passed.all():raise ValueError('Original scorer parity failed')
            check['condition']=label;checks.append(check)
            items=run_predictions(model,label,0,tasks,names,settings,report/'behavior',directory/'checkpoint.pt')
            predictions.append(items)
            f=feature_predictions(model,matrix,plan);f.insert(0,'condition',label)
            dest=report/'feature_predictions';dest.mkdir(exist_ok=True);f.to_csv(dest/f'{label}.csv.gz',index=False)
            s=summarize_features(f);s['condition']=label;s['width']=width;s['epoch']=epoch;features.append(s)
            ev=evaluate_model(model,probes);dest=report/'model_outputs';dest.mkdir(exist_ok=True);np.savez_compressed(dest/f'{label}.npz',**ev)
            for reference,data in [('baseline128_400',baseline_ev),('released_seed0',released_ev)]:
                geometry.append(dict(condition=label,width=width,epoch=epoch,reference=reference,**compare_evaluations(ev,data)))
            cells.append(dict(condition=label,width=width,epoch=epoch,primary_cell=epoch in cfg['epochs'],checkpoint_sha256=parent.io.sha(directory/'checkpoint.pt')))
    combined=pd.concat(predictions,ignore_index=True)
    olditems=pd.read_csv(oldreport/'all_behavior_items.csv.gz',low_memory=False)
    for oldlabel,label in [('released','released_seed0'),('human','human_no_cutoff_seed0')]:
        f=olditems[(olditems.condition==oldlabel)&(olditems.seed==0)].copy();f['condition']=label;predictions.append(f)
    # Replay baseline predictions must agree before using the existing baseline as reference.
    a=combined[combined.condition=='d128_e0400'].sort_values(['task','item_id'])
    b=olditems[(olditems.condition==cfg['condition'])&(olditems.seed==0)].sort_values(['task','item_id'])
    if not a[['task','item_id']].reset_index(drop=True).equals(b[['task','item_id']].reset_index(drop=True)) or not np.allclose(a.prediction,b.prediction,rtol=0,atol=1e-12,equal_nan=True):
        raise ValueError('Existing baseline native prediction parity failed')
    combined=pd.concat(predictions,ignore_index=True);combined.to_csv(report/'all_behavior_items.csv.gz',index=False)
    pd.concat(checks).to_csv(report/'original_scorer_parity.csv',index=False)
    pd.concat(features).to_csv(report/'feature_prevalence_summary.csv',index=False)
    pd.DataFrame(geometry).to_csv(report/'representation_comparisons.csv',index=False)
    pd.DataFrame(cells).to_csv(report/'cells.csv',index=False)
    frozen_geometry=pd.read_csv(oldreport/'input_and_semantic_geometry.csv')
    frozen_geometry[(frozen_geometry.condition==cfg['condition'])&(frozen_geometry.seed==0)].to_csv(report/'unchanged_input_and_semantic_geometry.csv',index=False)
    phenomena_by_model(combined[combined.task=='phenomena']).to_csv(report/'phenomena_statistics.csv',index=False)
    pairs=[('d512_e0400','d128_e0400'),('d128_e1600','d128_e0400'),('d512_e1600','d128_e0400'),
           ('d512_e1600','d128_e1600'),('d512_e1600','d512_e0400')]
    _statistics_table(combined,report/'statistics',workers,cfg['bootstrap_repetitions'],cfg['analysis_seed'],pairs)
    render_report(report)
    verify();parent.io.freeze(marker,dict(complete=True,single_seed=True,files={str(p):parent.io.sha(p) for p in report.rglob('*') if p.is_file()}))
    parent.io.atomic_json(out/'status.json',dict(stage='complete',complete=True,cells=4,seed=0,report=str(report)))


def render_report(report):
    from summarize_full_domain40 import overview
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out,_=locations();summary=pd.read_csv(report/'statistics/summary.csv');table=overview(summary)
    table.to_csv(report/'human_task_overview.csv',index=False)
    f=pd.read_csv(report/'feature_prevalence_summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    for width,color in [(128,'#246b8e'),(512,'#a54465')]:
        metrics=pd.read_csv(out/f'training/d{width}/epoch_1600/training_metrics.csv').groupby('epoch').mean(numeric_only=True)
        axes[0,0].plot(metrics.index+1,metrics.loss,label=f'{width}D',color=color)
        for stratum,style in [('singleton',':'),('shared>=2','-')]:
            s=f[(f.width==width)&(f.requested==1)&(f.location=='support')&(f.stratum==stratum)]
            axes[0,1].plot(s.epoch,s.recall,style,color=color,label=f'{width}D {stratum}')
        s=f[(f.width==width)&(f.requested==1)&(f.location=='query')&(f.stratum=='shared>=2')]
        axes[1,0].plot(s.epoch,s.recall,'o-',color=color,label=f'{width}D recall')
        axes[1,0].plot(s.epoch,s.precision,'s:',color=color,label=f'{width}D precision')
        rows=[]
        for epoch in config()['human_evaluation_epochs']:
            row=table[table.condition==f'd{width}_e{epoch:04d}'].iloc[0]
            rows.append((epoch,row.similarity_macro_r,row.induction_macro_r))
        v=np.asarray(rows);axes[1,1].plot(v[:,0],v[:,1],'o-',color=color,label=f'{width}D similarity')
        axes[1,1].plot(v[:,0],v[:,2],'s:',color=color,label=f'{width}D induction')
    for ax,title in zip(axes.flat,['Training objective','Support recall: fit versus sharing','Held-out shared-feature prediction','Human correlations: descriptive dataset means']):
        ax.set(title=title,xlabel='Epoch');ax.legend(fontsize=8);ax.axvline(400,color='.7',linestyle='--')
    for ext in ['png','pdf']:fig.savefig(report/f'capacity_exposure_learning.{ext}',dpi=180)
    plt.close(fig)
    main=['d128_e0400','d512_e0400','d128_e1600','d512_e1600']
    selected=table.set_index('condition').loc[main+['released_seed0','human_no_cutoff_seed0']].reset_index()
    keys=['induction_macro_r','similarity_macro_r','asymmetry_agreement','context_agreement','thematic_agreement','nonmonotonicity_agreement']
    fig,axes=plt.subplots(2,3,figsize=(18,8),layout='constrained')
    for i,(ax,key) in enumerate(zip(axes.flat,keys)):
        for j,row in enumerate(selected.itertuples()):
            ax.scatter(getattr(row,key),j,color='#246b8e' if row.condition in main else '#555555')
            if i>=2:
                part=summary[(summary.condition==row.condition)&(summary.task==key.replace('_agreement',''))&(summary.metric=='directional_agreement')].iloc[0]
                ax.plot([part.ci_low,part.ci_high],[j,j],color='#777777')
        ax.set(yticks=range(len(selected)),yticklabels=selected.condition,title=key.replace('_',' '),
            xlabel='Descriptive dataset mean r' if i<2 else 'Human directional agreement;95% item-only CI',xlim=(-.1,1.01))
        ax.invert_yaxis()
    for ext in ['png','pdf']:fig.savefig(report/f'all_human_tasks.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Capacity x Exposure: Exploratory Single-Seed Pilot','',
        'Four primary cells; the same frozen ISC40 embeddings,12,434-context matrix, seed0, sampler, zero padding, Adam/loss, episodes and original external human tasks. No ISC retraining or new judgments.',
        '128/400 exactly reproduces the existing checkpoint; longer runs preserve Adam and RNG.512/400 is reused from the512/1600 trajectory. See profile and prefix parity records.',
        'All uncertainty is conditional on ONE model seed and resamples human items only. There is no population-level seed uncertainty or confirmatory significance claim. Human CV mappings are measurement-only.',
        '', '| Cell | Induction mean r | Similarity mean r | Nonmonotonicity human-direction agreement |','|---|---:|---:|---:|']
    for label in main:
        r=table[table.condition==label].iloc[0]
        lines.append(f'| {label} | {r.induction_macro_r:.3f} | {r.similarity_macro_r:.3f} | {r.nonmonotonicity_agreement:.1%} |')
    lines += ['', '## Interpretation and Replication Decision','',
        'Inspect shared>=2 and original_eligible>=4 held-out query precision/recall, not singleton support fit alone. Singleton held-out query recall is undefined because no positive object remains after support exclusion; it is never encoded as zero. Fixed probes exclude padding and support from queries and use the same one- and requested-two-shot contexts across cells.',
        'Capacity changes both hidden layers and the context-to-task head; exposure increases updates4x. No unique attribution to one component of capacity is possible. Representation comparisons use RDMs/logits, never aligned or averaged hidden coordinates. Projection/source-only-zero limitations are inherited unchanged.',
        'Any apparent recovery is exploratory. A follow-up should replicate all four factorial cells using four paired seeds, then extend the same preregistered contrasts across remaining feature spaces. Do not launch that sweep automatically. If gains occur only in singleton support fit without shared-feature query or human-task recovery, that is not promising semantic generalization.',
        'Original per-dataset measures, item-level predictions, item-bootstrap intervals and paired contrasts are in behavior/, statistics/, and all_behavior_items.csv.gz. Qualitative phenomena are separate per model and are not human observations.',
        '', 'No full sweep was launched.']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['plan','prepare','profile','profile-worker','train','evaluate','all'],default='plan')
    parser.add_argument('--width',type=int,choices=[128,512]);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args(argv)
    if args.stage=='plan':print(json.dumps(config()));return 0
    if args.stage=='prepare':prepare()
    elif args.stage=='profile-worker':profile_worker(args.width)
    elif args.stage=='profile':profile()
    elif args.stage=='train':train()
    elif args.stage=='evaluate':evaluate(args.workers)
    elif args.stage=='all':profile();train();evaluate(args.workers)
    return 0
