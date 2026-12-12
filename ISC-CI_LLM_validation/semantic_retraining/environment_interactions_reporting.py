"""Source-backed figures and one escaped, portable HTML research report."""
from html import escape
import hashlib
import json
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study


def finite_plot_values(frame,label,value):
    valid=np.isfinite(pd.to_numeric(frame[value],errors='coerce'))
    if not valid.any():raise ValueError('No defined plot values; cannot fabricate zeros')
    return frame.loc[valid,label].astype(str).tolist(),frame.loc[valid,value].to_numpy(float)


def html_section(title,prose,table=None):
    return '<section><h2>'+escape(title)+'</h2><p>'+escape(prose).replace('\n','<br>')+'</p>'+(table.to_html(index=False,escape=True,na_rep='undefined') if table is not None else '')+'</section>'


def read_table(path):
    path=Path(path)
    if not path.exists():raise ValueError('Required result table missing: '+str(path))
    try:return pd.read_csv(path)
    except pd.errors.EmptyDataError:return pd.DataFrame()


def _verify_hashes(files):
    for filename,digest in files.items():
        if io.sha(Path(filename))!=digest:raise ValueError('Changed reporting source/output hash: '+filename)


def _immutable_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text()!=text:raise ValueError('Changed reporting output; use a new version: '+str(path))
        return
    temporary=path.with_name(path.name+'.temporary');temporary.write_text(text);temporary.replace(path)


def save_figure(number,title,frame,label,value,sources=(),*,mode='bar',panel=None,x=None,
                note='',scientific_status='evaluated'):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from PIL import Image
    folder=study.REPORT/'figures';folder.mkdir(parents=True,exist_ok=True)
    prefix=folder/f'figure_{number:02d}';marker=prefix.with_suffix('.json')
    source_hashes={str(p):io.sha(Path(p)) for p in sources}
    csv=frame.to_csv(index=False)
    signature=io.digest(dict(number=number,title=title,label=label,value=value,mode=mode,panel=panel,x=x,
        note=note,scientific_status=scientific_status,data_sha256=hashlib.sha256(csv.encode()).hexdigest()))
    if marker.exists():
        record=json.loads(marker.read_text());_verify_hashes(record['files']);_verify_hashes(record['source_hashes'])
        if record['signature']!=signature or record['source_hashes']!=source_hashes:
            raise ValueError('Changed completed figure inputs: '+str(number))
        return record
    finite_plot_values(frame,label,value)
    mask=np.isfinite(pd.to_numeric(frame[value],errors='coerce'))
    if mode=='scatter':
        if x is None or x not in frame:raise ValueError('Scatter figure requires an explicit paired x metric')
        mask &= np.isfinite(pd.to_numeric(frame[x],errors='coerce'))
    valid=frame.loc[mask].copy()
    if valid.empty:raise ValueError('No defined paired plot values; cannot draw an empty data plot')
    groups=list(valid.groupby(panel,sort=True,dropna=False)) if panel else [('',valid)]
    columns=min(2,len(groups));rows=int(np.ceil(len(groups)/columns))
    height=max(3.5,max(len(g) for _,g in groups)*.30+1.5) if mode=='bar' else 5
    fig,axes=plt.subplots(rows,columns,figsize=(12 if columns==1 else 18,height*rows+1),
                          squeeze=False,layout='constrained')
    try:
        for ax,(name,part) in zip(axes.flat,groups):
            values=part[value].to_numpy(float);labels=['\n'.join(textwrap.wrap(str(s),48)) for s in part[label]]
            if mode=='diagnostic':
                ax.axis('off');table=ax.table(cellText=[[s,f'{v:g}'] for s,v in zip(labels,values)],
                    colLabels=['Measured feasibility diagnostic','Value'],loc='center',cellLoc='left',colWidths=[.8,.2])
                table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2)
            elif mode=='scatter':
                if x is None:raise ValueError('Scatter figure requires an explicit paired x metric')
                xx=pd.to_numeric(part[x],errors='coerce').to_numpy(float);finite=np.isfinite(xx)
                if {'representation','decoder'}<=set(part):
                    from matplotlib.lines import Line2D
                    reps=sorted(frame.representation.unique());decoders=sorted(frame.decoder.unique())
                    palette=['#146b79','#c04f40','#5a7e39','#885c8f','#b38222','#4e657d','#707070']
                    colors={rep:palette[i%len(palette)] for i,rep in enumerate(reps)}
                    markers={decoder:['o','s','^','D','v'][i%5] for i,decoder in enumerate(decoders)}
                    for (rep,decoder),points in part.groupby(['representation','decoder'],sort=True):
                        ax.scatter(points[x],points[value],s=32,color=colors[rep],marker=markers[decoder],alpha=.65)
                    handles=[Line2D([],[],marker='o',linestyle='none',color=colors[r],label=r) for r in reps]
                    handles += [Line2D([],[],marker=markers[d],linestyle='none',color='#333333',label=d+' decoder') for d in decoders]
                    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),fontsize=7,frameon=False)
                else:ax.scatter(xx[finite],values[finite],s=35,color='#146b79',alpha=.8)
                ax.set_xlabel(x.replace('_',' '));ax.set_ylabel(value.replace('_',' '))
            elif mode=='bar':
                y=np.arange(len(labels));colors=['#146b79' if v>=0 else '#c9633e' for v in values]
                ax.barh(y,values,color=colors,height=.65)
                if {'ci_low','ci_high'}<=set(part):
                    lo=part.ci_low.to_numpy(float);hi=part.ci_high.to_numpy(float);finite=np.isfinite(lo)&np.isfinite(hi)&(lo<=values)&(hi>=values)
                    ax.errorbar(values[finite],y[finite],xerr=np.array([values[finite]-lo[finite],hi[finite]-values[finite]]),fmt='none',ecolor='#222222',capsize=2)
                ax.set_yticks(y,labels,fontsize=8);ax.invert_yaxis();ax.set_xlabel(value.replace('_',' '));ax.axvline(0,color='#777777',linewidth=.6)
            else:raise ValueError('Unknown scientific figure mode')
            if name!='':ax.set_title(str(name),fontsize=11)
            if mode!='diagnostic':
                ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.set_axisbelow(True)
        for ax in list(axes.flat)[len(groups):]:ax.set_visible(False)
        fig.suptitle(title,fontsize=14)
        if note:fig.supxlabel('\n'.join(textwrap.wrap(note,125)),fontsize=9)
        _immutable_text(prefix.with_name(prefix.name+'_source.csv'),csv)
        for suffix in ['.png','.pdf']:
            path=prefix.with_suffix(suffix);temporary=path.with_name(path.stem+'.temporary'+suffix)
            metadata={'CreationDate':None,'ModDate':None} if suffix=='.pdf' else None
            fig.savefig(temporary,dpi=180,metadata=metadata);temporary.replace(path)
    finally:plt.close(fig)
    with Image.open(prefix.with_suffix('.png')) as image:nonblank=bool(np.asarray(image.convert('RGB')).std()>1)
    if not nonblank:raise ValueError('Blank scientific figure')
    paths=[prefix.with_suffix('.png'),prefix.with_suffix('.pdf'),prefix.with_name(prefix.name+'_source.csv')]
    record=dict(figure=number,title=title,nonblank=nonblank,files={str(p):io.sha(p) for p in paths},
        source_tables=[str(p) for p in sources],source_hashes=source_hashes,signature=signature,
        scientific_status=scientific_status,note=note,undefined_rows_not_zero_filled=int(len(frame)-len(valid)))
    _verify_hashes(source_hashes);io.freeze(marker,record);return record


def novel_predictions():
    """Frozen candidate bank; native scores, no new behavior or model selection."""
    import torch
    from iscci_validation.training import load_trained_model
    from iscci_validation.simulations import score_arguments
    from . import causal_study,environment_interactions_sampling as sampling
    folder=study.OUTPUT/'novel'
    if study.done(folder):return
    path=causal_study.locations()[1]/'novel_candidate_stimuli.csv';stimuli=pd.read_csv(path);single=stimuli.copy();single['Premise 2']=np.nan
    io.freeze(folder/'stimuli_provenance.json',dict(path=str(path),sha256=io.sha(path),no_new_behavior=True,conditions_fixed_before_new_scores=study.config()['sampling_primary']))
    jobs=sampling.jobs();rows=[];names=causal_study.sources()['common'].current_object.tolist()
    for seed in range(4):
        ref=next(j for j in study.references() if j['environment']=='v6' and j['representation']=='ISC64' and j['seed']==seed)
        checkpoints={'uniform':ref['checkpoint']}
        for policy in study.config()['sampling_primary']:
            j=next(j for j in jobs if j['environment']=='v6' and j['policy']==policy and j['seed']==seed);checkpoints[policy]=str(Path(j['directory'])/'checkpoint.pt')
        for name,checkpoint in checkpoints.items():
            model,metadata=load_trained_model(Path(checkpoint));torch.set_num_threads(1)
            if metadata['object_names']!=names:raise ValueError('Novel prediction object alignment changed')
            margin=score_arguments(model,stimuli,names)-score_arguments(model,single,names)
            rows.extend(dict(candidate=i,condition=name,seed=seed,pair_minus_singleton=float(v)) for i,v in enumerate(margin))
    predictions=pd.DataFrame(rows);predictions.to_csv(folder/'predictions.csv',index=False);results=[]
    for condition in study.config()['sampling_primary']:
        for i,record in stimuli.iterrows():
            base=predictions[predictions.condition.eq('uniform')&predictions.candidate.eq(i)].sort_values('seed').pair_minus_singleton.to_numpy()
            other=predictions[predictions.condition.eq(condition)&predictions.candidate.eq(i)].sort_values('seed').pair_minus_singleton.to_numpy()
            results.append(dict(record,condition=condition,native_margin=float(base.mean()),modified_margin=float(other.mean()),robust_opposition=bool(np.isfinite(base).all() and np.isfinite(other).all() and base.mean()*other.mean()<0 and (np.sign(base)==np.sign(base.mean())).mean()>=.75 and (np.sign(other)==np.sign(other.mean())).mean()>=.75),
                status='preliminary_disagreement_prediction_not_human_validated',mechanism='Experience distribution changes; semantic embeddings and architecture held fixed',falsification='A prospective paired human comparison favors the opposing prediction; no observations collected'))
    pd.DataFrame(results).to_csv(study.REPORT/'novel_predictions.csv',index=False);study.finish(folder,extra_files=[study.REPORT/'novel_predictions.csv'])


ROOT_REPORTS=(
    'EXPERIMENT_1_6_CONTEXT_SAMPLING.md','EXPERIMENT_2_1C_HELD_OUT_INFORMATION.md',
    'EXPERIMENT_2_6_ENVIRONMENT_MECHANISM_INTERACTIONS.md','EXPERIMENT_1_4_CROSS_CATEGORY_STRUCTURE.md',
    'STATISTICAL_REPAIR_REPORT.md','ADOPTION_GATE_AUDIT.md','INDEPENDENT_QUERY_APPLICATION.md',
    'EXPERIMENT_COVERAGE_MANIFEST.md','THEORETICAL_SYNTHESIS.md','RECOMMENDED_NEXT_EXPERIMENTS.md')

# Explicit contracts from the workstream producers. Missing/renamed scientific
# fields stop reporting instead of selecting a plausible-looking substitute.
TABLES={
    'experience':('A/experience_summary.csv',['environment','policy','draw','context_prior_entropy_bits','effective_contexts','posterior_entropy_bits','query_membership_uncertainty_bits']),
    'a_behavior':('A/behavior_statistics.csv',['family','task','dataset','pearson_r']),
    'a_computational':('A/computational_summary.csv',['model','mechanism','evaluation_distribution','excess_brier','excess_logloss','context_kl']),
    'a_contrasts':('A/paired_contrasts.csv',['task','dataset','a','b','metric','difference','ci_low','ci_high']),
    'a_computational_intervals':('A/paired_computational_intervals.csv',['environment','policy','metric','difference','ci_low','ci_high','status','valid_bootstrap_draws']),
    'a_prior_interactions':('A/prior_mechanism_interactions.csv',['environment','policy','metric','difference','ci_low','ci_high','status','valid_bootstrap_draws']),
    'reconstruction':('B/reconstruction.csv',['scope','environment','partition','draw','seed','representation','decoder','mode','feature','brier','balanced_brier','prevalence_normalized_brier']),
    'calibration':('B/calibration.csv',['environment','representation','decoder','scope','mode','feature','bin','n','prediction','observed']),
    'b_query':('B/query_diagnostics.csv',['scope','environment','partition','draw','seed','representation','decoder','mode','episode','pathway','query_brier_excess','query_log_loss_excess']),
    'b_contrasts':('B/paired_contrasts.csv',['environment','partition_family','decoder','comparison','metric','difference','ci_low','ci_high','replication_status']),
    'c_interactions':('C/interaction_estimates.csv',['family','mechanism','stage','outcome','interaction_family','task','dataset','metric','estimate','ci_low','ci_high','shared_items','finite_replicates']),
    'c_coverage':('C/coverage_audit.csv',[]),
    'c_observed':('C/coverage_observed.csv',['family','mechanism','stage','task','dataset','total_items','defined_items']),
    'd_validity':('D/validity.csv',['environment','family','variant','draw','valid','primary_valid','bridge_drop','net_displacement','target_displacement','control_movement','bridge_separation']),
    'd_contrasts':('D/task_contrasts.csv',['environment','mechanism','task','analysis_stratum','metric','difference','ci_low','ci_high','status']),
    'd_interactions':('D/task_interactions.csv',['environment','mechanism','analysis_stratum','metric','difference','ci_low','ci_high','status']),
    'repair_comparison':('E/computational_old_vs_new.csv',['metric','difference_old','p_centered_bootstrap_old','difference','p_centered_bootstrap']),
    'repair':('E/paired_computational_contrasts.csv',['metric','difference','ci_low','ci_high','status','valid_bootstrap_draws']),
    'adoption_outcomes':('E/adoption_outcomes.csv',['environment','component','task','dataset','classification','shared_coverage','difference','ci_low','ci_high']),
    'adoption_gates':('E/adoption_gates.csv',['environment','component','eligible','computational_improvement','behavioral_noninferiority','coverage_pass']),
    'readout_status':('E/independent_query_application_status.csv',['id','environment','membership','seed','status','converged']),
    'readout_computational':('E/independent_query_computational.csv',['environment','membership','a','b','metric','difference','ci_low','ci_high','convergence_pass','analytical_superiority_interpretable','model_seeds','valid_bootstrap_draws']),
    'readout_behavior':('E/independent_query_behavior.csv',['environment','membership','a','b','metric','difference','ci_low','ci_high','convergence_pass','analytical_superiority_interpretable','model_seeds','valid_bootstrap_draws'])}

FRAGMENTS={
    'B':'B/RESULTS.md','C':'C/RESULTS.md','D':'D/RESULTS.md',
    'repair':'E/STATISTICAL_REPAIR_REPORT.md','adoption':'E/ADOPTION_GATE_AUDIT.md',
    'readout':'E/INDEPENDENT_QUERY_APPLICATION.md'}


def _require_completed_workstreams():
    for name in 'ABCDE':
        path=study.OUTPUT/'workstreams'/name/'status.json'
        if not path.exists() or study.read(path).get('complete') is not True:
            raise ValueError('Incomplete workstream '+name+'; final reporting is not permitted')
    progress=study.OUTPUT/'B/progress.json'
    if progress.is_file() and study.read(progress).get('pending'):
        raise ValueError('Incomplete B jobs remain pending, not scientific stops')


def _final_statistics():
    """Saved-output statistics only; neither sidecar fits nor evaluates a model."""
    from . import environment_interactions_sampling_statistics as statistics
    sampling=statistics.run();readout=statistics.independent_query_summary()
    if sampling.get('status')!='complete':raise ValueError('A paired statistics remain incomplete')
    if readout.get('status')!='complete':raise ValueError('E3 readout statistics require all24 completed readouts')
    return dict(status='complete',sampling=sampling,readout=readout)


def _bool(values):
    mapped=values.map(lambda v:str(v).lower()).map({'true':True,'false':False,'1':True,'0':False})
    if mapped.isna().any():raise ValueError('Undefined/nonboolean reporting validity flag')
    return mapped.astype(bool)


def _conditional_sources():
    folder=study.REPORT/'C_sampling_cross'
    paths=[p for p in folder.rglob('*') if p.is_file()] if folder.exists() else []
    manifest=study.OUTPUT/'C_sampling_cross/manifest.json'
    if manifest.is_file():paths.append(manifest)
    return sorted(set(paths))


def _conditional_fragment(paths):
    text=['## Conditional Environment by Sampling Cross', '']
    if not paths:
        return '\n'.join(text+['Optional C6 output was not supplied. Trigger status is not reported; '
            'absence is not a failed gate or a zero interaction. No conditional fit/effect is asserted.', ''])
    text += ['Conditional scope is separate from the primary fit inventory. This renderer consumes the '
        'producer decision and direct four-cell uncertainty; it does not evaluate the gate, authorize fits, '
        'or infer an interaction from significance labels.', '']
    manifests=[p for p in paths if p.name=='manifest.json']
    for path in manifests:
        record=study.read(path)
        if not isinstance(record,dict):raise ValueError('Conditional C6 manifest must be an object')
        triggered=record.get('triggered')
        text += [('Triggered: '+('yes' if triggered else 'no')+'.') if isinstance(triggered,bool) else
            'Trigger status was not explicitly supplied as manifest.triggered; no decision is inferred.']
        text += ['Producer manifest: `'+str(path)+'`.', '```json',json.dumps(record,indent=2,sort_keys=True),'```','']
    if not manifests:text += ['Trigger status has no supplied manifest; refer to the producer fragment without inferring a decision.','']
    result=study.REPORT/'C_sampling_cross/RESULTS.md'
    if result in paths:text += [result.read_text(),'']
    text += ['Provenance paths (all source-hashed):']+['- `'+str(p)+'`' for p in paths]+['']
    return '\n'.join(text)


def _load_sources():
    tables={};paths=[Path(__file__)]
    for key,(filename,columns) in TABLES.items():
        path=study.REPORT/filename
        try:frame=read_table(path)
        except ValueError as exc:raise ValueError(filename.split('/')[0]+' reporting contract: '+str(exc)) from exc
        missing=set(columns)-set(frame)
        if missing:raise ValueError(filename.split('/')[0]+' reporting contract missing columns in '+filename+': '+', '.join(sorted(missing)))
        tables[key]=frame;paths.append(path)
    manifest_path=study.OUTPUT/'A/manifest.json'
    if not manifest_path.exists():raise ValueError('A computational figure requires its explicit job manifest')
    jobs=pd.DataFrame(study.read(manifest_path)['jobs'])
    if not {'id','environment','policy','draw','seed'}<=set(jobs):
        raise ValueError('A job manifest identity contract is incomplete')
    tables['a_jobs']=jobs;paths.append(manifest_path)
    fragments={}
    for key,filename in FRAGMENTS.items():
        path=study.REPORT/filename
        if not path.is_file():raise ValueError('Required numerical result fragment missing: '+filename)
        fragments[key]=path.read_text();paths.append(path)
    # A does not promise a RESULTS.md; its actual numeric tables are the contract.
    for filename in ['A/RESULTS.md','B/native_query_diagnostics.csv','B/learning_trajectories.csv',
                     'B/singular_spectrum.csv','C/pending_contrasts.csv','D/execution_status.json',
                     'A/sampling_statistics_provenance.json','E/independent_query_statistics_provenance.json']:
        path=study.REPORT/filename
        if path.is_file():
            paths.append(path)
            if filename=='A/RESULTS.md':fragments['A']=path.read_text()
    conditional=_conditional_sources();paths+=conditional
    fragments['C_sampling_cross']=_conditional_fragment(conditional)
    status=tables['readout_status']
    expected={(e,m,s) for e in ['human_unified','v6'] for m in ['explicit','known','oof'] for s in range(4)}
    actual=set(map(tuple,status[['environment','membership','seed']].to_numpy()))
    if len(status)!=24 or actual!=expected or not status.status.eq('completed').all():
        raise ValueError('E3 readout completion contract requires the exact24 primary jobs')
    for key in ['a_contrasts','a_computational_intervals','a_prior_interactions','b_contrasts',
                'c_interactions','d_contrasts','d_interactions','repair','readout_computational','readout_behavior']:
        f=tables[key];value='estimate' if key=='c_interactions' else 'difference'
        if f.empty:continue
        undefined=~np.isfinite(f[value])
        for inference in ['p_centered_bootstrap','holm_p','ci_low','ci_high']:
            if inference in f and (undefined&np.isfinite(f[inference])).any():
                raise ValueError('Undefined statistic retains numerical inference: '+key)
    for key in ['readout_computational','readout_behavior']:
        f=tables[key];finite=np.isfinite(f.difference)
        if (finite&f.model_seeds.ne(4)).any():raise ValueError('E3 primary inference requires four paired model seeds')
        interpretable=_bool(f.analytical_superiority_interpretable)
        if (interpretable&(~_bool(f.convergence_pass))).any():
            raise ValueError('E3 analytical superiority cannot bypass convergence')
    progress=study.OUTPUT/'B/progress.json'
    if progress.is_file():paths.append(progress)
    paths += [study.OUTPUT/'workstreams'/name/'status.json' for name in 'ABCDE']
    return tables,fragments,sorted(set(paths))


def accessibility_query_pairs(reconstruction,query):
    """Join descriptive feature accessibility and query error by full frozen identity."""
    keys=['scope','environment','partition','draw','seed','representation','decoder','mode']
    for frame,columns in [(reconstruction,keys+['balanced_brier']),(query,keys+['pathway','query_brier_excess'])]:
        if not set(columns)<=set(frame):raise ValueError('B paired accessibility/query contract is incomplete')
    reconstruction=reconstruction[(reconstruction['mode']=='oof')&reconstruction.representation.ne('PREVALENCE')]
    query=query[(query['mode']=='oof')&query.pathway.eq('reconstructed_memberships')]
    a=reconstruction.groupby(keys,dropna=False).balanced_brier.agg(accessibility_balanced_brier='mean',feature_scores='size').reset_index()
    b=query.groupby(keys,dropna=False).query_brier_excess.agg(query_brier_excess='mean',episodes='size').reset_index()
    paired=a.merge(b,on=keys,how='outer',validate='one_to_one',indicator=True)
    if paired.empty or not paired['_merge'].eq('both').all():raise ValueError('Unpaired B accessibility/query identity')
    return paired.drop(columns='_merge')


def sampling_computational_points(frame,jobs):
    """Registered policy-family descriptives, not confidence intervals or fits."""
    from .environment_interactions_sampling import policy_family
    identity=jobs[['id','environment','policy','draw','seed']].rename(columns={'id':'model'})
    if identity.model.duplicated().any():raise ValueError('Duplicate A manifest model identity')
    if frame.duplicated(['model','mechanism','evaluation_distribution']).any():
        raise ValueError('Duplicate A computational model/distribution/mechanism rows')
    joined=frame.merge(identity,on='model',how='left',validate='many_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():raise ValueError('Unregistered model ID in A computational manifest join')
    joined['policy_family']=joined.policy.map(policy_family)
    keys=['environment','policy_family','mechanism','evaluation_distribution'];rows=[]
    for key,part in joined.groupby(keys,sort=True,dropna=False):
        shuffled=key[1].endswith('_shuffled');draws=[0,1,2] if shuffled else [-1]
        expected={(d,s) for d in draws for s in range(4)}
        units=set(map(tuple,part[['draw','seed']].to_numpy()))
        if len(part)!=len(expected) or units!=expected:
            raise ValueError('A descriptive policy family requires its paired four-seed/registered-draw inventory')
        row=dict(zip(keys,key));row.update(model_count=len(part),network_seeds=4,
            independent_prior_draws=3 if shuffled else 0,prior_draw_ids=json.dumps(draws),
            aggregation='equal-weight job means; descriptive only; no inferential CI')
        for metric in ['excess_brier','excess_logloss','context_kl']:
            finite=np.isfinite(part[metric]);row[metric]=float(part[metric].mean()) if finite.all() else np.nan
            row[metric+'_defined_models']=int(finite.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _labels(frame,columns):
    frame=frame.copy();frame['label']=frame[columns].astype(str).agg(' / '.join,axis=1)
    return frame


def _primary_d(validity):
    return validity[validity.family.eq('D1cross')&validity.variant.ne('relaxed_source_k10')].copy()


def _feasibility_diagnostics(validity):
    rows=[]
    for environment,part in _primary_d(validity).groupby('environment',sort=True):
        for name,value in [
            ('Attempted independent draws',part.draw.nunique()),
            ('Valid primary draws',part.loc[_bool(part.primary_valid),'draw'].nunique()),
            ('Minimum registered removals per draw',part.target_displacement.min()),
            ('Minimum achieved removals per draw',part.net_displacement.min()),
            ('Maximum removal shortfall', (part.target_displacement-part.net_displacement).max())]:
            rows.append(dict(environment=environment,measure=name,value=float(value),
                label=environment+' / '+name,data_kind='feasibility_diagnostic_not_behavior'))
    if not rows:raise ValueError('D feasibility contract has no primary candidate draws')
    return pd.DataFrame(rows)


def figure_specs(tables):
    """Prespecified metrics/filters; no favorable-outcome or significance selection."""
    t=tables;specs=[]
    def add(number,title,frame,value,sources,**kwargs):
        defined=np.isfinite(pd.to_numeric(frame[value],errors='coerce'))
        if kwargs.get('mode')=='scatter':defined &= np.isfinite(pd.to_numeric(frame[kwargs['x']],errors='coerce'))
        if not defined.any():
            counts=pd.DataFrame(dict(label=['Result rows','Defined estimates'],value=[len(frame),0],
                                     data_kind='availability_diagnostic_not_effect'))
            kwargs.update(mode='diagnostic',panel=None,x=None,scientific_status='undefined',note='No defined effects. Counts describe availability, not zero effects.')
            title+=': UNDEFINED';frame=counts;value='value'
        specs.append(dict(number=number,title=title,frame=frame,label='label',value=value,
                          sources=[study.REPORT/p for p in sources],**kwargs))
    f=_labels(t['experience'],['policy','draw'])
    add(1,'Context sampling and induced experience',f,'effective_contexts',[TABLES['experience'][0]],
        panel='environment',note='Effective contexts under each registered prior; exact prior moments. Posterior uncertainty and MC parity remain in the source tables.')
    f=sampling_computational_points(t['a_computational'],t['a_jobs'])
    f['panel']=f.environment+' / '+f.evaluation_distribution
    f=_labels(f,['policy_family','mechanism'])
    add(2,'Exact-reference versus learned query inference',f,'excess_brier',[TABLES['a_computational'][0]],
        panel='panel',note='Prespecified policy families, equal-weight means across four seeds and three shuffled draws where applicable; descriptive points, not CIs. Full IDs join A/manifest.json. Paired intervals remain in A/paired_computational_intervals.csv.')
    specs[-1]['sources'].append(study.OUTPUT/'A/manifest.json')
    f=t['reconstruction'];held=f[(f.scope=='heldout')&(f['mode']=='oof')]
    group=['environment','representation','decoder']
    means=held.groupby(group,dropna=False).balanced_brier.agg(balanced_brier='mean',feature_seed_draw_scores='size',defined_balanced_scores='count').reset_index()
    add(3,'Target-excluded semantic property recovery',_labels(means,['representation','decoder']),'balanced_brier',
        [TABLES['reconstruction'][0],TABLES['b_contrasts'][0]],panel='environment',
        note='Descriptive macro feature/seed/draw balanced Brier; lower is better. OOF decoder transfer on known objects, not encoding unseen concepts. Paired tests are separate.')
    frozen=f[(f.scope=='frozen')&(f['mode']=='oof')]
    means=frozen.groupby(group,dropna=False).balanced_brier.agg(balanced_brier='mean',feature_seed_draw_scores='size',defined_balanced_scores='count').reset_index()
    add(4,'Linear, logistic and nonlinear accessibility',_labels(means,['representation','decoder']),'balanced_brier',
        [TABLES['reconstruction'][0]],panel='environment',
        note='Frozen representations have seen these target properties. Fixed-budget nonlinear decoder failure is not proof of information absence.')
    pairs=accessibility_query_pairs(t['reconstruction'],t['b_query'])
    pairs['panel']=pairs.environment+' / '+pairs.scope
    add(5,'Accessibility and reconstructed query prediction',_labels(pairs,['representation','decoder','partition','seed']),
        'query_brier_excess',[TABLES['reconstruction'][0],TABLES['b_query'][0]],
        mode='scatter',x='accessibility_balanced_brier',panel='panel',
        note='Each point is a paired representation/partition/draw/seed/decoder. Exact-support memberships supply the posterior; no CI training on excluded targets. Descriptive association, not causal mediation.')
    c=t['c_interactions'];c=c[c.outcome.eq('behavioral')&c.interaction_family.eq('environment_x_mechanism')&c.stage.eq('CI')&c.metric.eq('paper_statistic')].copy()
    c['panel']=c.family+' / '+c.mechanism
    add(6,'Environment by computational mechanism interactions',_labels(c,['task','dataset']),'estimate',
        [TABLES['c_interactions'][0]],panel='panel',note='Direct paired interaction estimates and intervals, not differences of significance. No averaging correlations across datasets. Other stages and task interactions remain in C tables.')
    add(7,'Cross-category manipulation validity',_labels(t['d_validity'],['variant','family','draw']),
        'bridge_drop',[TABLES['d_validity'][0]],panel='environment',
        note='All candidates, including invalid and separately named relaxed draws. Bridge decrease is a structural diagnostic, not a behavioral effect. Registered drop gate: 0.05; separation gate: 0.02; control movement: 0.25.')
    d=_primary_d(t['d_validity']);valid=bool(_bool(d.primary_valid).any())
    if not valid:
        add(8,'Cross-category task consequences: UNTESTED',_feasibility_diagnostics(t['d_validity']),
            'value',[TABLES['d_validity'][0],TABLES['d_contrasts'][0],TABLES['d_interactions'][0]],
            mode='diagnostic',scientific_status='scientific_stop',
            note='Registered feasibility failure, not cross-category absence or behavioral irrelevance. No valid primary draws: no task-effect estimates. Necessary/sufficient claims are not supported.')
    else:
        d=t['d_contrasts'];d=d[d.metric.eq('pearson_r')&d.mechanism.eq('native')]
        add(8,'Task-specific cross-category intervention consequences',_labels(d,['analysis_stratum','task']),
            'difference',[TABLES['d_contrasts'][0],TABLES['d_interactions'][0]],panel='environment',
            note='D1 minus D2 on shared-defined items; task specificity requires direct task interactions, not a general decline.')
    e=t['readout_computational'];e=e[e.metric.eq('excess_brier')].copy()
    e['convergence_label']=np.where(_bool(e.convergence_pass),'validated plateau','optimization-inconclusive')
    add(9,'Mathematical versus independently learned application',_labels(e,['membership','a','b','convergence_label']),
        'difference',[TABLES['readout_computational'][0],TABLES['readout_status'][0]],panel='environment',
        note='Four-seed paired Brier-excess contrasts; positive learned-minus-reference favors the reference. Analytical-superiority interpretation is forbidden if any readout fails convergence.')
    a=t['adoption_outcomes'].groupby(['environment','classification'],dropna=False).size().reset_index(name='outcome_tests')
    add(10,'Behavioral tradeoffs and adoption-gate failures',_labels(a,['classification']),'outcome_tests',
        [TABLES['adoption_outcomes'][0],TABLES['adoption_gates'][0]],panel='environment',
        note='Counts of prespecified outcome tests, not independent effect estimates. Distinguish deterioration, noninferiority, missing coverage and inconclusive precision; do not relax the frozen adoption gates.')
    return specs


def _markdown_table(frame,columns=None):
    if columns is None:columns=list(frame)
    columns=[c for c in columns if c in frame]
    if frame.empty or not columns:return 'No evaluated rows; no numerical effect is asserted.'
    def cell(v):
        if isinstance(v,(float,np.floating)):return f'{v:.6g}' if np.isfinite(v) else 'undefined'
        return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame[columns].itertuples(index=False,name=None)])


def _inference_summary(frame,value='difference'):
    if frame.empty:return 'No evaluated contrasts are available; this is not evidence of no effect.'
    finite=np.isfinite(frame[value]);interval=finite&np.isfinite(frame.ci_low)&np.isfinite(frame.ci_high)
    excluded=interval&((frame.ci_low>0)|(frame.ci_high<0))
    result=f'{int(finite.sum())}/{len(frame)} observed contrasts are defined; {int(interval.sum())} have finite intervals and {int(excluded.sum())} intervals exclude zero before multiplicity correction.'
    if 'holm_p' in frame:
        p=np.isfinite(frame.holm_p)
        result+=f' Holm-adjusted p-values are defined for {int(p.sum())} tests; {int((p&frame.holm_p.lt(.05)).sum())} are below .05.'
    return result+' These counts summarize the registered family, not independent discoveries or unique causal mechanisms.'


def _documents(tables,fragments,novel):
    t=tables;primary=_primary_d(t['d_validity']);passed=int(_bool(primary.primary_valid).sum())
    attempts=len(primary);dstop=passed==0
    old=t['repair_comparison'];bad=int(((~np.isfinite(old.difference_old))&np.isfinite(old.p_centered_bootstrap_old)).sum())
    newbad=int(((~np.isfinite(old.difference))&np.isfinite(old.p_centered_bootstrap)).sum())
    if newbad:raise ValueError('Numerical repair still assigns p-values to undefined observed statistics')
    adoption=t['adoption_gates'];eligible=int(_bool(adoption.eligible).sum())
    status=t['readout_status'];converged=int(_bool(status.converged).sum())
    c=t['c_interactions'];cprimary=c[c.outcome.eq('behavioral')&c.interaction_family.eq('environment_x_mechanism')&c.stage.eq('CI')&c.metric.eq('paper_statistic')]
    recon=t['reconstruction'];oof=recon[recon['mode'].eq('oof')]
    bsummary=oof.groupby(['scope','environment','representation','decoder'],dropna=False).agg(
        balanced_brier=('balanced_brier','mean'),brier=('brier','mean'),feature_seed_draw_scores=('feature','size'),
        defined_balanced_scores=('balanced_brier','count')).reset_index()
    counts=pd.DataFrame([dict(table=TABLES[key][0],rows=len(frame),role='source-backed scientific input') for key,frame in t.items() if key in TABLES]
        +[dict(table='OUTPUT/A/manifest.json',rows=len(t['a_jobs']),role='registered model/policy/draw/seed identities')])
    common=('Shared-defined items are primary. Maximum coverage, item identities, original decision/LCA parameters, '
        'paired network seeds and independent environmental draws remain distinct. No thresholds were selected on human outcomes. '
        'Undefined quantities are not zero effects; nonsignificance is not equivalence.')
    dmeaning=(f'{passed}/{attempts} registered primary draw candidates passed validity. '
        +('Task-specific consequences are UNTESTED because the registered feasibility gates failed. ' if dstop else
          'Only valid primary D1/D2 draws enter neural comparisons. ')
        +'This is a registered feasibility failure when invalid, not a fundamental impossibility theorem, cross-category absence, '
        'or evidence that bridges are behaviorally irrelevant. Neither necessity nor sufficiency follows from invalid manipulations.')
    acontrast=t['a_contrasts'];acontrast=acontrast[acontrast.metric.eq('pearson_r')]
    atext=('# Experiment 1.6: Context Sampling and Experience\n\n'
        +'Identical semantic knowledge can imply different inference under different experience priors. '
        +'The measured prior moments and model errors below separate distributional implications from approximation error; '
        +'a better human correlation does not identify a human experience distribution.\n\n'
        +_inference_summary(t['a_prior_interactions'])+'\n\n## Experience and Uncertainty\n\n'
        +_markdown_table(t['experience'],['environment','policy','draw','context_prior_entropy_bits','effective_contexts',
            'posterior_entropy_bits','query_membership_uncertainty_bits'])
        +'\n\n## Shared-Item Behavioral Contrasts\n\n'+_markdown_table(acontrast,['task','dataset','a','b','metric','difference','ci_low','ci_high','holm_p'])
        +'\n\n## Prior Effects Versus Learning Effects\n\n'+_markdown_table(t['a_prior_interactions'])
        +'\n\nThe direct contrast is (native policy minus native uniform) minus (exact policy minus exact uniform). '
        +'It is not inferred by comparing significance labels. Priors and learning exposure both change in the primary design. '
        +'Own and common-uniform evaluation distributions remain separate. Figure 2 collapses shuffled policy draws only '
        +'for descriptive equal-weight means across the registered four seeds and three shuffled draws; it does not display inferential CIs.\n\n'
        +'## Paired Computational Intervals\n\n'+_markdown_table(t['a_computational_intervals'])+'\n\n'
        +fragments.get('A','A numerical tables, not a separate RESULTS fragment, are the frozen reporting contract.')+'\n\n'+common+'\n')
    btext=('# Experiment 2.1C: Held-Out Information\n\n'
        +f'{int(oof.scope.eq("heldout").sum())} OOF feature/seed/draw/decoder scores concern excluded properties; '
        +f'{int(oof.scope.eq("frozen").sum())} concern properties already seen by frozen representations. '
        +'These are different scientific questions and are never pooled as held-out generalization.\n\n'
        +_inference_summary(t['b_contrasts'])+'\n\n## Accessibility and Generalization\n\n'
        +_markdown_table(bsummary)+'\n\nMeans are descriptive macro error summaries, not independent feature tests. '
        +'B/paired_contrasts.csv supplies hierarchical object/feature-draw/seed inference. Failed nonlinear decoding '
        +'does not establish information absence or a converged decoder. Object-disjoint decoder transfer does not '
        +'mean that ISC encoded previously unseen concepts. Native supervised-CI query diagnostics use their separate original inventory.\n\n'
        +'## Validated Workstream Findings\n\n'+fragments['B']+'\n\n'+common+'\n')
    ctext=('# Experiment 2.6: Environment by Computational Mechanism\n\n'
        +f'{len(cprimary)} primary CI-stage behavioral interaction rows are reported without averaging across tasks or datasets. '
        +_inference_summary(cprimary,'estimate')+'\n\n'
        +'The estimand is (null minus intact for the named mechanism) minus (null minus intact for native ISC-CI). '
        +'Its sign identifies differential environmental sensitivity, not an aggregate ranking or proof of a unique mechanism. '
        +'Historical randomized V6 and constrained B1/B2 remain different environments.\n\n'
        +'## Direct Interaction Estimates\n\n'+_markdown_table(cprimary,['family','mechanism','stage','task','dataset','metric',
            'estimate','ci_low','ci_high','holm_p','shared_items','finite_replicates'])
        +'\n\n## Validated Workstream Findings\n\n'+fragments['C']+'\n\n'
        +fragments['C_sampling_cross']+'\n\n'+common+'\n')
    dtext=('# Experiment 1.4: Cross-Category Structure\n\n'+dmeaning+'\n\n'
        +'A valid intact D0 does not make D1/D2 valid. The gates concern magnitude, bridge decrease, matched control '
        +'separation and control movement jointly. A separately named relaxed intervention cannot replace constrained primary draws. '
        +'A relaxed V6 draw may pass bridge-drop/separation gates yet fail the registered movement gate; this is reported as such, not impossible semantic reorganization.\n\n'
        +'## Measured Feasibility\n\n'+_markdown_table(t['d_validity'],['environment','variant','family','draw','primary_valid',
            'bridge_drop','bridge_separation','control_movement','target_displacement','net_displacement','stop_reasons'])
        +'\n\n## Task Consequences\n\n'+('UNTESTED. Figure 8 contains only measured feasibility counts/shortfalls. No synthetic zero behavioral effects are drawn.\n\n' if dstop else
            _markdown_table(t['d_contrasts'])+'\n\n'+_markdown_table(t['d_interactions'])+'\n\n')
        +'## Validated Workstream Findings\n\n'+fragments['D']+'\n\n'+common+'\n')
    repairtext=('# Statistical Repair\n\n'
        +f'{bad} frozen contrasts had undefined observed statistics accompanied by numerical p-values. '
        +f'The corresponding repaired table has {newbad} such invalid inferences. '
        +'Correcting a numerical defect changes inferential validity, not the cognitive mechanism or training history.\n\n'
        +_inference_summary(t['repair'])+'\n\n## Numerical Repair and Audit\n\n'+fragments['repair']
        +'\n\n## Repaired Contrasts\n\n'+_markdown_table(t['repair'])+'\n')
    adoptiontext=('# Adoption-Gate Audit\n\n'
        +f'{eligible}/{len(adoption)} environment/component combinations satisfy the frozen combined adoption gates. '
        +'Failure to establish noninferiority can reflect deterioration, undefined outcomes, insufficient coverage, '
        +'or inadequate precision; it does not by itself establish harm or equivalence.\n\n'
        +_markdown_table(adoption)+'\n\n## Outcome-Level Failure Decomposition\n\n'
        +_markdown_table(t['adoption_outcomes'].groupby(['environment','component','classification'],dropna=False).size().reset_index(name='outcome_tests'))
        +'\n\n## Validated Workstream Findings\n\n'+fragments['adoption']+'\n\n'+common+'\n')
    readouttext=('# Independent Query Application\n\n'
        +f'{len(status)}/24 primary readouts are complete; {converged}/{len(status)} pass the registered convergence diagnostic. '
        +'Each environment/membership comparison uses four paired seeds. A failed plateau audit makes analytical superiority '
        +'optimization-inconclusive, even when its loss contrast is numerically defined.\n\n'
        +_inference_summary(t['readout_computational'])+'\n\n## Four-Seed Computational Contrasts\n\n'
        +_markdown_table(t['readout_computational'])+'\n\n## Four-Seed Behavioral Contrasts\n\n'
        +_markdown_table(t['readout_behavior'])+'\n\n## Validated Workstream Findings\n\n'+fragments['readout']+'\n')
    coveragetext=('# Experiment Coverage Manifest\n\n'
        +'All five workstreams have completed their registered execution or documented scientific stops. '
        +f'D has {passed}/{attempts} valid primary draw candidates; E has {len(status)}/24 completed readouts. '
        +'Completed orchestration is not the same as a defined contrast or adequate item coverage.\n\n'
        +'## Source Inventory\n\n'+_markdown_table(counts)+'\n\n## Environment/Mechanism Audit\n\n'
        +_markdown_table(t['c_coverage'])+'\n\n## Observed Item Coverage\n\n'+_markdown_table(t['c_observed'])
        +'\n\nB/paired_contrasts.csv records partition/seed completeness. D/validity.csv records failed and relaxed draws. '
        +'E/adoption_outcomes.csv records original/shared coverage and gate-specific missingness. '
        +'reporting_sources.json hashes every consumed source; figure_manifest.json hashes all ten PNG/PDF/CSV bundles.\n\n'
        +fragments['C_sampling_cross']+'\n\n'+common+'\n')
    synthesis=('# Theoretical Synthesis\n\n'
        +'The explanatory target is how semantic knowledge, experience and computational mechanisms interact, not whether '
        +'ISC-CI wins an aggregate model ranking. Direct registered contrasts support conclusions only in their measured domain.\n\n'
        +'## Semantic Knowledge\n\n'+dmeaning+'\n\n'
        +'## Semantic Learning\n\n'+f'Target-excluded OOF scores: {int(oof.scope.eq("heldout").sum())}. '
        +_inference_summary(t['b_contrasts'])+' Compression/accessibility differences must be qualified by retained information, '
        +'decoder family and held-out scope; an unsuccessful decoder does not prove absent information.\n\n'
        +'## Experience\n\n'+_inference_summary(t['a_prior_interactions'])
        +' Changes in an exact prior and differential learning exposure are not independently manipulated here. '
        +'Policy alignment with human experience is not established by favorable human prediction.\n\n'
        +'## Context Inference\n\n'+_inference_summary(t['a_computational_intervals'])
        +' Exact-reference error separates posterior implications from neural approximation, using own and common evaluation distributions. '
        +'Exact inference is not presumed to be human inference.\n\n'
        +'## Context Application\n\n'+f'{converged}/{len(status)} readouts pass convergence; {eligible}/{len(adoption)} component/environment gates pass. '
        +_inference_summary(t['readout_computational'])+' A readout optimization failure cannot establish analytical superiority.\n\n'
        +'## Interactions\n\n'+_inference_summary(cprimary,'estimate')
        +' Interpret effect estimates and uncertainty by task, environment, mechanism and intervention stage. '
        +'Do not infer interaction from differences in significance.\n\n'+fragments['C_sampling_cross']+'\n\n'
        +'## Numerical Integrity\n\n'+f'{bad} invalid historical p-values were identified; {newbad} remain in the repaired comparison. '
        +'These corrections strengthen the analysis without retroactively changing environmental validity thresholds.\n')
    robust=int(_bool(novel.robust_opposition).sum())
    recommended=('# Recommended Next Experiments\n\n'
        +f'The fixed native A2/A5 disagreement bank contains {robust}/{len(novel)} candidate/policy rows meeting its registered '
        +'four-seed sign-opposition screen. These are preliminary model-disagreement predictions, not validated human effects. '
        +'The screen is not a new behavioral data collection or an outcome-selected model search.\n\n'
        +'## Preregistered Disagreement Tests\n\n'+_markdown_table(novel)
        +'\n\n## Evidence-Constrained Priorities\n\n'
        +'1. Test held-out stimuli where the fixed native sampling models disagree; preserve the candidate identities, '
        +'counterbalance argument order and preregister falsification against the model contrast. No responses are collected here.\n'
        +'2. Use direct environment-by-mechanism effects and uncertainty to choose a targeted replication, not the best aggregate correlation.\n'
        +'3. If a new cross-category intervention is pursued, preregister a new magnitude/control-movement feasibility design '
        +'and assess it before human outcomes. Do not relax this completed study or relabel invalid draws as a successful null experiment.\n'
        +'4. Address readout/decoder convergence failures with a separately budgeted diagnostic only where they block a specific '
        +'comparison; do not start an architecture or training-duration sweep.\n\n'
        +'These are recommendations, not authorization for stage extensions, new fits, paid calls or behavioral collection.\n')
    return dict(zip(ROOT_REPORTS,[atext,btext,ctext,dtext,repairtext,adoptiontext,readouttext,coveragetext,synthesis,recommended]))


def _consolidated_html(documents,figures):
    css='''body{font:15px/1.55 system-ui,sans-serif;color:#202626;background:#fff;margin:0}header,main,nav{max-width:1180px;margin:auto;padding:22px}header{border-bottom:3px solid #146b79}h1{font-size:29px;letter-spacing:0}h2{font-size:22px}nav{display:flex;gap:12px;flex-wrap:wrap}a{color:#146b79}article{padding:25px 0;border-bottom:1px solid #cdd6d4}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.5 ui-monospace,monospace}details{margin:15px 0;padding:12px;border:1px solid #cdd6d4}figure{margin:25px 0}figure img{width:100%;height:auto}figcaption{color:#454d4b;font-size:13px}.stop{border-left:5px solid #a84630;padding:12px;background:#fff7f4}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px;text-align:left;border-bottom:1px solid #dce2e0}@media print{nav,summary{display:none}details{display:block}article{break-before:page}figure{break-inside:avoid}}'''
    sections=[];navigation=[]
    positions={1:0,2:0,3:1,4:1,5:1,6:2,7:3,8:3,9:6,10:5}
    for index,(filename,doc) in enumerate(documents.items()):
        title=doc.splitlines()[0].removeprefix('# ');navigation.append(f'<a href="#report-{index}">{escape(title)}</a>')
        lead=doc.split('\n\n',1)[1].split('\n## ',1)[0]
        part=f'<article id="report-{index}">'+html_section(title,lead)
        part+='<p><a href="'+escape(filename,quote=True)+'">Full Markdown report</a></p>'
        for figure in figures:
            if positions[figure['figure']]!=index:continue
            png=next(p for p in figure['files'] if p.endswith('.png'))
            source=next(p for p in figure['files'] if p.endswith('.csv'))
            pdf=next(p for p in figure['files'] if p.endswith('.pdf'))
            def relative(p):return escape(str(Path(p).relative_to(study.REPORT)),quote=True)
            if figure['scientific_status']=='scientific_stop':
                part+='<p class="stop">UNTESTED: registered feasibility failure. Diagnostic counts are not zero behavioral effects.</p>'
            part+='<figure><img loading="lazy" src="'+relative(png)+'" alt="'+escape(figure['title'],quote=True)+'">'
            part+='<figcaption>'+escape(figure['title'])+'. '+escape(figure['note'])+' <a href="'+relative(source)+'">Source CSV</a> | <a href="'+relative(pdf)+'">PDF</a></figcaption></figure>'
        part+='<details><summary>Numerical findings, source tables and full workstream fragments</summary><pre>'+escape(doc)+'</pre></details></article>'
        sections.append(part)
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        +'<title>ISC-CI Environmental and Computational Interactions</title><style>'+css+'</style></head><body>'
        +'<header><h1>ISC-CI Environmental and Computational Interactions</h1><p>Semantic knowledge, experience, context inference and contextual application.</p></header>'
        +'<nav>'+''.join(navigation)+'</nav><main>'+''.join(sections)+'</main></body></html>\n')


def reports():
    """Finalize only completed studies; immutable, source-hashed and resumable."""
    folder=study.OUTPUT/'reporting'
    if study.done(folder):
        recorded=study.read(study.REPORT/'reporting_sources.json')
        _verify_hashes(recorded['sources'])
        if recorded.get('conditional_source_paths',[])!=list(map(str,_conditional_sources())):
            raise ValueError('Changed optional C6 source inventory; use a new reporting version')
        return study.read(folder/'complete.json')
    _require_completed_workstreams();study.verify();study.budget()
    statistics=_final_statistics()
    tables,fragments,paths=_load_sources()
    specs=figure_specs(tables)
    # Only the original helper performs frozen native forwards; it runs after
    # every workstream and both saved-output statistical summaries are complete.
    novel_predictions();novel=read_table(study.REPORT/'novel_predictions.csv')
    if not {'robust_opposition','condition'}<=set(novel):raise ValueError('Frozen novel-candidate report contract missing')
    paths.append(study.REPORT/'novel_predictions.csv')
    sources={str(p):io.sha(p) for p in paths}
    source_record=dict(sources=sources,contracts={k:v[0] for k,v in TABLES.items()},statistics=statistics,
        conditional_source_paths=list(map(str,_conditional_sources())),
        scientific_scope='completed workstreams and registered feasibility stops; no report-side fitting')
    io.freeze(study.REPORT/'reporting_sources.json',source_record)
    documents=_documents(tables,fragments,novel)
    for name,doc in documents.items():_immutable_text(study.REPORT/name,doc)
    figures=[]
    for spec in specs:
        figures.append(save_figure(**spec));study.budget()
    io.freeze(study.REPORT/'figure_manifest.json',figures)
    _immutable_text(study.REPORT/'index.html',_consolidated_html(documents,figures))
    _verify_hashes(sources)
    files=[study.REPORT/name for name in ROOT_REPORTS]+[study.REPORT/'index.html',
        study.REPORT/'figure_manifest.json',study.REPORT/'reporting_sources.json']
    files += [Path(path) for figure in figures for path in figure['files']]
    files += sorted((study.REPORT/'figures').glob('figure_*.json'))
    study.finish(folder,extra_files=files+list(map(Path,sources)),complete=True,
                 root_reports=list(ROOT_REPORTS),figures=10,historical_inputs_unchanged=True)
    study.budget();return study.read(folder/'complete.json')
