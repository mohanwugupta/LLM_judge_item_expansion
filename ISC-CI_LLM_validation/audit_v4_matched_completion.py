"""Same discovery candidates, source-only versus completed human-rating prediction."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_v4_compression import DATA,ROOT,PROJECT
from iscci_validation.behavior import load_tasks,item_table,safe_correlation,cross_validated_mapping
from iscci_validation.candidate_sampling import predict_similarity,paired_intervals
from iscci_validation.matched_completion import matched_columns
from iscci_validation.provenance import sha256_file,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/v4_matched_completion_20261201_v1')
    p.add_argument('--plot-dependency-dir',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use a fresh output directory')
    args.output.mkdir(parents=True)
    selection=ROOT/'reports/v4_candidate_behavior_20261201_v1/selected_candidate_ids.json'
    directory=ROOT/'artifacts/v4_matrices'
    source_path=directory/'v4_ensemble_source_only.csv'
    complete_path=directory/'v4_ensemble_calibrated.csv'
    metadata_path=directory/'matrix_manifest.json'
    data_dir=ROOT/'upstream/IntegratedSemanticsControlContextInference/data'
    prior_path=ROOT/'artifacts/human_behavior_validation_v4_20261002/similarity_levels_1_2_items.csv'
    paths=[selection,source_path,complete_path,metadata_path,DATA/'human.csv',prior_path,*data_dir.rglob('*.csv')]
    hashes={str(x.relative_to(PROJECT)):sha256_file(x) for x in paths}
    protocol=dict(scope='Existing293objects, raw-feature similarity, no training/paid calls',
                  candidate_selection='Exact27discovery selections previously fixed; no new outcome-based selection',
                  modes=['candidate_matched','native_retention','shared_retained'],
                  retention='Unchanged >3positive objects where applied',
                  primary='Paired completed-minus-source correlations on the same finite original human items',
                  coverage='Undefined zero-vector predictions stay missing; full original denominator disclosed',
                  bootstrap='200paired object draws; conditional on subset and fixed CV maps',
                  scientific_changes=False)
    write_json(args.output/'protocol.json',protocol)
    choices=json.loads(selection.read_text());manifest=json.loads(metadata_path.read_text())
    names=pd.read_csv(DATA/'human.csv',index_col=0).index
    source=pd.read_csv(source_path,index_col=0).loc[names]
    completed=pd.read_csv(complete_path,index_col=0).loc[names]
    assert source.columns.equals(completed.columns) and source.shape==(293,133017)
    for path,key in [(source_path,'v4_ensemble_source_only'),(complete_path,'v4_ensemble_calibrated')]:
        assert sha256_file(path)==manifest['matrix_sha256'][key]
    lookup={x:i for i,x in enumerate(source.columns)}
    excluded=set(manifest['excluded_candidate_ids'])
    tasks=load_tasks(data_dir);items,_=item_table('similarity',tasks['similarity'])
    prior=pd.read_csv(prior_path)
    parity=[]
    for condition,frame in [('v4_ensemble_source_only',source),('v4_ensemble_calibrated',completed)]:
        x=frame.values[:,frame.sum(0).to_numpy()>3]
        prediction=predict_similarity(x,names,items)
        old=prior[(prior.condition==condition)&(prior.level=='raw_feature_matrix')].set_index('item_id').loc[items.item_id,'prediction'].to_numpy()
        assert np.array_equal(np.isfinite(prediction),np.isfinite(old))
        error=float(np.nanmax(abs(prediction-old)));assert error<1e-12
        parity.append(dict(condition=condition,retained_features=x.shape[1],maximum_error=error))
    write_json(args.output/'native_prediction_parity.json',parity)
    records,outputs,inventories=[],[],[]
    for choice in choices:
        ids=choice['candidate_ids'];known=[v for v in ids if v in lookup]
        assert all(v in lookup or v in excluded for v in ids)
        selected=[lookup[v] for v in known]
        a,b=source.values[:,selected],completed.values[:,selected]
        for mode in protocol['modes']:
            si,ci=matched_columns(a,b,mode)
            s,c=a[:,si],b[:,ci]
            inventories.append(dict(policy=choice['policy'],budget=choice['candidate_budget'],draw=choice['draw'],mode=mode,
                                    source_ids=[known[i] for i in si],completed_ids=[known[i] for i in ci],
                                    incomplete_candidates=[v for v in ids if v in excluded]))
            f=items.copy();f['source_prediction']=predict_similarity(s,names,items)
            f['completed_prediction']=predict_similarity(c,names,items)
            for label in ['source','completed']:
                mapped=f.copy();mapped['prediction']=f[label+'_prediction']
                f[label+'_cv_prediction']=cross_validated_mapping(mapped,5).cv_prediction
            f['common_finite']=np.isfinite(f.source_prediction)&np.isfinite(f.completed_prediction)
            for key in ['policy','draw']:f[key]=choice[key]
            f['candidate_budget'],f['mode']=choice['candidate_budget'],mode
            outputs.append(f)
            for domain,g in f.groupby('dataset'):
                common=g.common_finite.to_numpy();h=g.human.to_numpy()
                sp,cp=g.source_prediction.to_numpy(),g.completed_prediction.to_numpy()
                sr=safe_correlation(h[common],sp[common]);cr=safe_correlation(h[common],cp[common])
                pair=g.copy();pair['prediction']=np.where(common,cp,np.nan)
                intervals=paired_intervals(pair,np.where(common,sp,np.nan),200,20261201)
                record=dict(policy=choice['policy'],candidate_budget=choice['candidate_budget'],draw=choice['draw'],mode=mode,
                    domain=domain,source_features=s.shape[1],completed_features=c.shape[1],
                    source_empty_objects=int((s.sum(1)==0).sum()),completed_empty_objects=int((c.sum(1)==0).sum()),
                    original_items=len(g),common_items=int(common.sum()),common_coverage=float(common.mean()),
                    source_coverage=float(np.isfinite(sp).mean()),completed_coverage=float(np.isfinite(cp).mean()),
                    source_common_r=sr,completed_common_r=cr,delta_r=cr-sr,
                    source_available_r=safe_correlation(h,sp),completed_available_r=safe_correlation(h,cp),
                    source_common_spearman=safe_correlation(h[common],sp[common],'spearman'),
                    completed_common_spearman=safe_correlation(h[common],cp[common],'spearman'),**intervals)
                for label in ['source','completed']:
                    cv=g[label+'_cv_prediction'].to_numpy();valid=common&np.isfinite(cv)
                    record[label+'_cv_common_rmse']=float(np.sqrt(np.mean((cv[valid]-h[valid])**2))) if valid.any() else np.nan
                records.append(record)
        print(json.dumps(dict(policy=choice['policy'],budget=choice['candidate_budget'],draw=choice['draw'],source_positive_columns=int((a.sum(0)>3).sum()))),flush=True)
    scores=pd.DataFrame(records);scores.to_csv(args.output/'per_draw_domain_results.csv',index=False)
    pd.concat(outputs).to_csv(args.output/'item_predictions.csv',index=False)
    write_json(args.output/'selected_vocabularies.json',inventories)
    metrics=['source_features','completed_features','source_empty_objects','completed_empty_objects','source_common_r','completed_common_r',
             'delta_r','source_available_r','completed_available_r','common_coverage','source_coverage','completed_coverage']
    macro=scores.groupby(['policy','candidate_budget','draw','mode'])[metrics].mean().reset_index()
    macro.to_csv(args.output/'descriptive_domain_averages.csv',index=False)
    summary=macro.groupby(['policy','candidate_budget','mode'])[metrics].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(args.output/'summary.csv',index=False)
    sys.path.insert(0,str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure
    fig,axes=plt.subplots(3,3,figsize=(13,10),layout='constrained')
    for row,mode in enumerate(protocol['modes']):
        for col,policy in enumerate(sorted(scores.policy.unique())):
            ax=axes[row,col];g=macro[(macro['mode']==mode)&(macro.policy==policy)].groupby('candidate_budget')
            for label,color in [('source','#397ca4'),('completed','#bc5d3e')]:
                stat=g[label+'_common_r'].agg(['mean','std'])
                ax.errorbar(stat.index,stat['mean'],stat['std'],marker='o',color=color,label=label,capsize=3)
            ax.set(title=policy.replace('_',' ')+'\n'+mode.replace('_',' '),xlabel='Candidates selected',ylabel='Human rating r, common pairs')
            ax.grid(alpha=.15)
            other=ax.twinx();coverage=g.common_coverage.mean();other.plot(coverage.index,coverage.values,color='#6e6e6e',ls=':',label='Pair coverage');other.set(ylim=(0,1.05),ylabel='Common pair coverage')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Matched candidates: source-only versus completion; correlations must be read with coverage',fontsize=11)
    save_figure(fig,'matched_completion',args.output/'figures')
    assert all(sha256_file(PROJECT/x)==h for x,h in hashes.items())
    write_json(args.output/'manifest.json',dict(complete=True,protocol=protocol,source_hashes=hashes,
        source_preservation=True,selections=len(choices),comparison_rows=len(scores),item_rows=sum(map(len,outputs)),
        implementation_hashes={str(x.relative_to(PROJECT)):sha256_file(x) for x in [Path(__file__),ROOT/'iscci_validation/matched_completion.py']},
        outputs={str(x.relative_to(args.output)):sha256_file(x) for x in args.output.rglob('*') if x.is_file()}))


if __name__=='__main__':main()
