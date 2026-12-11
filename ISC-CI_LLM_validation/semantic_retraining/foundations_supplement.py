"""Remaining read-only foundations analyses; writes completion_v1 only."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist,squareform
from scipy.special import expit
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_study,causal_execution,unified_expansion
from .foundations_math import PosteriorHybrid
from .foundations_completion_math import subspace_overlap,prototype_scores,SemanticInformedAdapter,robust_candidates,NumericalHybrid
from .experience_math import Experience,InferenceAdapter
from .experience_evaluation import analytic_items
from .unified_evaluation import _tasks
from iscci_validation.behavior import item_table,predict_task,metrics_for_items,cross_validated_mapping
from iscci_validation.training import load_trained_model
from iscci_validation.simulations import score_arguments,model_similarity_context_predictions

OUTPUT=study.OUTPUT/'completion_v1'
REPORT=study.REPORT/'completion_v1'


def read(path):return json.loads(Path(path).read_text())


def done(folder):
    marker=Path(folder)/'complete.json'
    if marker.exists():causal_execution._verify(read(marker)['files']);return True
    Path(folder).mkdir(parents=True,exist_ok=True);return False


def finish(folder,**extra):
    folder=Path(folder);io.freeze(folder/'complete.json',dict(files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()},**extra))


def models():
    record=causal_execution.plan();envs={e['id']:e for e in record['environments']};out=[]
    for j in record['jobs']:
        if j['kind']!='CI':continue
        env=j['environment'];source='human350' if env.startswith('A') else 'random277' if env=='B_reference_random' else env if j['localization'] in ['ISC','BOTH'] else 'v6277'
        out.append(dict(**j,context_matrix=envs[j.get('context_environment',env)]['context']['path'],semantic_environment=source))
    for c in causal_study.sources()['registry']['contexts']:
        if c['condition'] in ['nova277_restricted228_min4','nova787_restricted228_min4']:
            out.append(dict(id=c['id'],seed=c['seed'],checkpoint=c['checkpoint'],context_matrix=c['matrix'],semantic_environment=c['condition'].split('_restricted')[0],localization='context'))
    return out


def representations():
    folder=OUTPUT/'representations'
    if done(folder):return
    from . import luna_stage1_figures as triplets,luna_epoch_extension as extension
    from .nova_stage1_comparisons import matched_triplets
    registry=study.prepare();objects=causal_study.sources()['common'];original=objects.original_index.tolist()
    variants=read(extension.v4.OLD_REPORT/'source_data/mapping_variants.json')
    trials=triplets.original_trials(unified_expansion.previous.previous.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
    selected,maps,excluded=matched_triplets(trials,variants,original);pd.DataFrame(excluded).to_csv(folder/'excluded_triplets.csv',index=False)
    rows=[];feature_rows=[];trial_rows=[];mode_rows=[]
    taxonomy=read(study.ROOT.parent/'configs/stage1_collection/taxonomy_33_collection.json');families={c['id']:c['family'] for c in taxonomy['classes']};probe_rows=[]
    for e in registry['environments']:
        z=np.load(study.OUTPUT/'representations'/e['id']/'representations.npz');idx=np.array(e['common_indices']);raw=z['RAW'][idx];u,s,_=np.linalg.svd(raw-raw.mean(0),full_matrices=False)
        targets=np.load(study.OUTPUT/'probes'/e['id']/'targets_and_exclusions.npz')['target_ids']
        for label in z.files:
            if label in ['common_indices','object_ids']:continue
            x=z[label][idx];xc=x-x.mean(0);energy=float(np.sum(xc*xc));cos=1-squareform(pdist(x,'cosine'))
            rows.append(dict(environment=e['id'],representation=label,object_subspace_overlap=subspace_overlap(raw,x),centered_energy=energy))
            projected=np.sum((u.T@xc)**2,axis=1)
            mode_rows.extend(dict(environment=e['id'],representation=label,mode=i,raw_energy=float(s[i]**2),representation_energy=float(v),fraction=float(v/energy) if energy else np.nan) for i,v in enumerate(projected))
            for target in targets:
                members=raw[:,target]>0;within=np.outer(members,members)&~np.eye(228,dtype=bool);between=members[:,None]!=members[None,:]
                feature_rows.append(dict(environment=e['id'],representation=label,target=int(target),prevalence=int(members.sum()),cohesion=float(cos[within].mean()-cos[between].mean())))
            seed=int(label.rsplit('seed',1)[-1]) if 'seed' in label else -1
            for variant,part in selected.items():trial_rows.extend(triplets.trial_predictions(cos,part,{variant:maps[variant]},e['id']+'/'+label,seed))
        p=pd.read_csv(study.OUTPUT/'probes'/e['id']/'statistics.csv');p['domain_label']=p.task_id.map(families) if e['id']!='human350' else 'Unverified original numeric task correspondence';p['taxonomy_status']='automated/reconstructed; not human-validated' if e['id']!='human350' else 'Original numeric groups; names not inferred';probe_rows.append(p)
    pd.DataFrame(rows).to_csv(folder/'subspace_alignment.csv',index=False);pd.DataFrame(mode_rows).to_csv(folder/'mode_amplification.csv',index=False)
    pd.DataFrame(feature_rows).to_csv(folder/'feature_specific_geometry.csv',index=False);pd.DataFrame(trial_rows).to_csv(folder/'original_triplet_items.csv.gz',index=False)
    pd.concat(probe_rows).to_csv(folder/'domain_probe_statistics.csv',index=False)
    nova=[]
    for name in ['nova277','nova787','nova787_matched_vocab','nova787_verified_aux']:
        e=next(e for e in registry['environments'] if e['id']==name);matrix=pd.read_csv(e['matrix'],index_col=0).iloc[e['common_indices']];ref=next(e for e in registry['environments'] if e['id']=='nova277');base=pd.read_csv(ref['matrix'],index_col=0).iloc[ref['common_indices']];common=sorted(set(matrix.columns)&set(base.columns))
        nova.append(dict(environment=name,shared_features=len(common),shared_membership_differences=int((matrix[common].values!=base[common].values).sum()),additional_features=len(set(matrix.columns)-set(base.columns)),additional_positive_cells=int(matrix.loc[:,~matrix.columns.isin(common)].values.sum())))
    pd.DataFrame(nova).to_csv(folder/'nova_membership_audit.csv',index=False);finish(folder)


def prototype(job,matrix,network,folder):
    x=matrix.values;N,F=x.shape;ids=np.unique(np.linspace(0,F-1,min(F,32)).astype(int));rng=np.random.default_rng(20261211)
    contexts=[];test=[];labels=[];held_supports=[]
    with torch.no_grad():
        for c,f in enumerate(ids):
            members=np.flatnonzero(x[:,f]);ss=[]
            for _ in range(32):
                t=int(rng.integers(1,3));ss.append(rng.choice(members,t,replace=False).tolist()+[N]*(2-t))
            reps=network.get_context_rep(torch.tensor(ss));contexts.append(reps[:16].mean(0).numpy());test.extend(reps[16:].numpy());labels.extend([c]*16);held_supports.extend(ss[16:])
        result=prototype_scores(np.array(contexts),np.array(test),labels)
        result.update(model=job['id'],library_size=len(ids),distribution_shift='Averaged context representations; synthetic-only oracle')
        if result['validated']:
            pred=[];native=[];truth=x[:,ids[np.array(labels)]].T;mask=np.ones_like(truth,bool)
            for i,s in enumerate(held_supports):mask[i,np.array(s)[np.array(s)<N]]=False
            for start in range(0,len(labels),32):
                idx=np.array(labels[start:start+32]);c=torch.tensor(np.array(contexts)[idx],dtype=torch.float32);q=torch.arange(N).repeat(len(c),1)
                pred.extend(torch.sigmoid(network.get_ft_output(q,c).squeeze(-1)).numpy());native.extend(torch.sigmoid(network.get_ft_output(q,torch.tensor(np.array(test[start:start+32]),dtype=torch.float32)).squeeze(-1)).numpy())
            pred=np.array(pred);native=np.array(native);result['oracle_query_brier']=float(np.mean((pred[mask]-truth[mask])**2));result['inferred_query_brier_same_episodes']=float(np.mean((native[mask]-truth[mask])**2))
            label_probs=torch.softmax(network.context_to_task_output(torch.tensor(np.array(contexts),dtype=torch.float32)),-1).numpy();result['prototype_global_label_probability']=float(label_probs[np.arange(len(ids)),ids].mean())
            np.savez_compressed(folder/'validated_prototype_membership.npz',feature_ids=ids,prototype_probability=pred,native_probability=native,truth=truth,query_mask=mask)
        np.savez_compressed(folder/'prototype_validation.npz',feature_ids=ids,prototype=contexts,heldout_context=test,heldout_labels=labels,heldout_support=held_supports)
    io.freeze(folder/'prototype_validation.json',result)


def analytic_behavior(adapter,experience,names):
    rows=[]
    for task,data in _tasks('common').items():
        if task!='context':items=analytic_items(task,data,adapter,names)
        else:
            items,_=item_table(task,data);values=[]
            for _,r in items.iterrows():
                supported=all(experience.infer([names.index(r['Premise 1']),names.index(r[option])])['status']=='defined' for d in ['Distractor 1','Distractor 2'] for option in ['Conclusion 1','Conclusion 2',d])
                values.append(model_similarity_context_predictions(r,adapter,names,20260804)['model_effect'] if supported else np.nan)
            items['prediction']=values
        rows.append(items)
    return pd.concat(rows,ignore_index=True)


def model_diagnostics(job):
    folder=OUTPUT/'models'/job['id']
    if done(folder):
        child=folder/'prototype_completion_v2'
        if not done(child):
            network,_=load_trained_model(Path(job['checkpoint']));network.eval();prototype(job,pd.read_csv(job['context_matrix'],index_col=0),network,child);finish(child)
        precision_oracle(job,folder)
        return
    network,meta=load_trained_model(Path(job['checkpoint']));network.eval();torch.set_num_threads(1);matrix=pd.read_csv(job['context_matrix'],index_col=0);names=matrix.index.tolist()
    if names!=meta['object_names'] or matrix.columns.tolist()!=meta['task_names']:raise ValueError('Diagnostic model alignment changed')
    e=Experience(matrix.values);embedding=network.input_to_independent.weight.detach().numpy()[:-1];hybrid=PosteriorHybrid(network,matrix.values,matrix.columns.tolist(),meta['task_names'])
    # Score with the unedited released batching/argument helper on the same adapter.
    from iscci_validation.behavior_fidelity import original_analysis
    loader=SimpleNamespace(dataset=SimpleNamespace(df=pd.DataFrame(index=names)))
    with original_analysis(unified_expansion.previous.previous.UPSTREAM) as analysis:
        data=_tasks('common')['induction'].copy();a=analysis.calc_argument_strength(data,hybrid,loader)['ISC-CI'].values;b=score_arguments(hybrid,data,names)
    error=float(np.max(abs(a-b)))
    if error>1e-5:raise ValueError('Hybrid original scorer parity failed')
    io.freeze(folder/'scorer_parity.json',dict(passed=True,max_absolute_error=error,tolerance=1e-5))
    child=folder/'prototype_completion_v2';child.mkdir(exist_ok=True);prototype(job,matrix,network,child);finish(child)
    informed=SemanticInformedAdapter(e,embedding,.5);items=analytic_behavior(informed,e,names);items['condition']=job['id'];items.to_csv(folder/'semantic_informed_items.csv.gz',index=False)
    cache=OUTPUT/'deterministic_cache';cache.mkdir(exist_ok=True)
    exact_path=cache/(io.sha(Path(job['context_matrix']))+'.csv.gz')
    if not exact_path.exists():analytic_behavior(InferenceAdapter(e,'actual'),e,names).to_csv(exact_path,index=False)
    exact=pd.read_csv(exact_path);exact['condition']=job['id'];exact.to_csv(folder/'exact_items.csv.gz',index=False)
    source=next(v for v in study.prepare()['environments'] if v['id']==job['semantic_environment']);semantic=pd.read_csv(source['matrix'],index_col=0).iloc[source['common_indices']];semantic=semantic.loc[:,semantic.sum(0)>=4]
    semexp=Experience(semantic.values);sem_path=cache/(job['semantic_environment']+'_semantic.csv.gz')
    if not sem_path.exists():analytic_behavior(InferenceAdapter(semexp,'actual'),semexp,names).to_csv(sem_path,index=False)
    semitems=pd.read_csv(sem_path);semitems['condition']=job['id'];semitems.to_csv(folder/'semantic_only_items.csv.gz',index=False)
    # Saturation sensitivities reuse frozen logits; LCA changes are explicitly recomputed.
    sensitivities=[]
    hybrid_items=pd.read_csv(study.OUTPUT/'localization'/job['id']/'hybrid_items.csv.gz')
    for clip in [1e-5,1e-7,1e-9]:
        h=NumericalHybrid(network,matrix.values,clip)
        context,_=predict_task('context',_tasks('common')['context'],h,names,20260804);context['clip']=clip;context['score_scale']='float64_clipping_logit_LCA';sensitivities.append(context)
    for scale in ['logit','probability']:
        f=hybrid_items[hybrid_items.task.isin(['thematic','nonmonotonicity','asymmetry'])].copy();f['score_scale']=scale;f['clip']=1e-7
        if scale=='probability':f['prediction']=expit(f.argument2_logit)-expit(f.argument1_logit)
        sensitivities.append(f)
    pd.concat(sensitivities).to_csv(folder/'decision_sensitivity_items.csv.gz',index=False)
    # Calibration uses training-distribution targets, never human response fitting.
    z=np.load(study.OUTPUT/'localization'/job['id']/'query_decomposition.npz');cal=[]
    for i,s in enumerate(z['support']):
        result=e.infer(s)
        if result['status']!='defined':continue
        target=e.membership(result['posterior'])[:-1];mask=np.ones(len(names),bool);mask[s[s<len(names)]]=False
        for label in ['native','hybrid','semantic_informed']:
            pred=z[label][i,:-1]
            for k in range(10):
                m=mask&(pred>=k/10)&(pred<(k+1)/10 if k<9 else pred<=1)
                if m.any():cal.append(dict(probe=i,mechanism=label,bin=k,n=int(m.sum()),prediction=float(pred[m].mean()),exact_target=float(target[m].mean())))
    pd.DataFrame(cal).to_csv(folder/'query_calibration.csv',index=False)
    posterior=[];membership=[]
    for s in z['support']:
        r=e.infer(s);posterior.append(r['posterior']);membership.append(e.membership(r['posterior']))
    np.savez_compressed(folder/'explicit_oracle_readouts.npz',support=z['support'],exact_context_posterior=posterior,exact_membership=membership,generating_context_membership=z['generating_context_oracle'],feature_ids=np.array(matrix.columns,dtype=str),readout='Fixed analytic X, not a native hidden-state substitution')
    finish(folder,checkpoint_sha256=io.sha(Path(job['checkpoint'])))
    precision_oracle(job,folder)
    print(json.dumps(dict(stage='completion_diagnostic',model=job['id'])),flush=True)


def precision_oracle(job,folder):
    child=folder/'precision_oracle_completion_v2'
    if done(child):return
    if (folder/'explicit_oracle_readouts.npz').exists():
        for name in ['explicit_oracle_readouts.npz','decision_sensitivity_items.csv.gz']:shutil.copy2(folder/name,child/name)
    else:
        # Preserve earlier smoke outputs and save corrected precision diagnostics separately.
        network,meta=load_trained_model(Path(job['checkpoint']));network.eval();matrix=pd.read_csv(job['context_matrix'],index_col=0);e=Experience(matrix.values);z=np.load(study.OUTPUT/'localization'/job['id']/'query_decomposition.npz');posterior=[];membership=[]
        for support in z['support']:
            r=e.infer(support);posterior.append(r['posterior']);membership.append(e.membership(r['posterior']))
        np.savez_compressed(child/'explicit_oracle_readouts.npz',support=z['support'],exact_context_posterior=posterior,exact_membership=membership,generating_context_membership=z['generating_context_oracle'],feature_ids=np.array(matrix.columns,dtype=str),readout='Fixed analytic X, not a native hidden-state substitution')
        rows=[]
        for clip in [1e-5,1e-7,1e-9]:
            f,_=predict_task('context',_tasks('common')['context'],NumericalHybrid(network,matrix.values,clip),meta['object_names'],20260804);f['clip']=clip;f['score_scale']='float64_clipping_logit_LCA';rows.append(f)
        pd.concat(rows).to_csv(child/'decision_sensitivity_items.csv.gz',index=False)
    finish(child)


def novel():
    folder=OUTPUT/'novel'
    if done(folder):return
    arguments=pd.read_csv(causal_study.locations()[1]/'novel_candidate_stimuli.csv');names=causal_study.sources()['common'].current_object.tolist();values={};all_models=models();single=arguments.copy();single['Premise 2']=np.nan
    def margins(j):
        n,meta=load_trained_model(Path(j['checkpoint']));matrix=pd.read_csv(j['context_matrix'],index_col=0);h=PosteriorHybrid(n,matrix.values,matrix.columns.tolist(),meta['task_names'])
        return score_arguments(n,arguments,names)-score_arguments(n,single,names),score_arguments(h,arguments,names)-score_arguments(h,single,names)
    baseline=[margins(next(j for j in all_models if j.get('environment')=='B0' and j['seed']==seed)) for seed in range(4)]
    values['shared_AA_native']=np.array([v[0] for v in baseline]);values['shared_AA_hybrid']=np.array([v[1] for v in baseline])
    for family in ['B1','B2']:
        effects={}
        for loc in ['ISC','CI','BOTH']:
            native=[];hybrid=[]
            for draw in range(3):
                ns=[];hs=[]
                for seed in range(4):
                    j=next(j for j in all_models if j.get('environment')==f'{family}_draw{draw}' and j['localization']==loc and j['seed']==seed);a,b=margins(j)
                    ns.append(a-baseline[seed][0]);hs.append(b-baseline[seed][1])
                native.append(ns);hybrid.append(hs)
            effects[loc]=(np.array(native),np.array(hybrid));values[family+'_'+loc+'_native_delta']=effects[loc][0];values[family+'_'+loc+'_hybrid_delta']=effects[loc][1]
        a,b=effects['CI'];f=arguments.copy();f['robust_opposition']=robust_candidates(a,b);f['native_mean']=a.mean((0,1));f['hybrid_mean']=b.mean((0,1));f['effect']='Context degradation: delta from shared actual/actual pair-minus-singleton margin'
        for loc in ['ISC','BOTH']:
            a,b=effects[loc];f[loc+'_native_delta']=a.mean((0,1));f[loc+'_hybrid_delta']=b.mean((0,1));f[loc+'_robust_opposition']=robust_candidates(a,b)
        a=effects['BOTH'][0]-effects['ISC'][0]-effects['CI'][0];b=effects['BOTH'][1]-effects['ISC'][1]-effects['CI'][1];f['factorial_native']=a.mean((0,1));f['factorial_hybrid']=b.mean((0,1));f['factorial_robust_opposition']=robust_candidates(a,b)
        f['plausibility']='Random combination; no feature assignments changed; semantic plausibility unverified';f.to_csv(folder/(family+'_candidates.csv'),index=False)
    np.savez_compressed(folder/'all_draw_seed_predictions.npz',**values);finish(folder)


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    representations()
    for j in models():model_diagnostics(j)
    novel();io.freeze(OUTPUT/'supplement_complete.json',dict(complete=True,scope='supplementary offline diagnostics; not final entire-study completion'))


if __name__=='__main__':run()
