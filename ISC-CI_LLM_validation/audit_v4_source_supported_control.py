"""Same full source-supported vocabulary, before versus after atomic judging."""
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():raise ValueError('Use fresh output')
    args.output.mkdir(parents=True)
    sp=DATA/'v4_ensemble_source_only.csv'
    cp=ROOT/'artifacts/v4_matrices/v4_ensemble_calibrated.csv'
    bank=PROJECT/'artifacts/v4/discovery/candidate_bank.csv'
    data_dir=ROOT/'upstream/IntegratedSemanticsControlContextInference/data'
    paths=[sp,cp,bank,PROJECT/'build_v4_matrices.py',*data_dir.rglob('*.csv')]
    hashes={str(p.relative_to(PROJECT)):sha256_file(p) for p in paths}
    source=pd.read_csv(sp,index_col=0)
    completed=pd.read_csv(cp,usecols=['word',*source.columns]).set_index('word').loc[source.index,source.columns]
    metadata=pd.read_csv(bank,usecols=['candidate_id','n_source_words','source_words']).set_index('candidate_id',drop=False)
    source_supported=set(metadata.loc[metadata.n_source_words>3,'candidate_id'])
    # The frozen source matrix excludes64incomplete candidates as documented.
    excluded=set(json.loads((ROOT/'artifacts/v4_matrices/matrix_manifest.json').read_text())['excluded_candidate_ids'])
    assert set(source.columns).issubset(source_supported-excluded)
    write_json(args.output/'source_semantics_audit.json',dict(
        metadata_supported=len(source_supported),frozen_pruned_source_features=len(source.columns),
        source_only_definition='resolved_binary_calibrated AND source_generated; build_v4_matrices.py:241-243',
        source_only_is_not_unjudged=True,
        supported_but_not_retained_pruned=sorted(source_supported-set(source.columns))))
    tasks=load_tasks(data_dir);items,_=item_table('similarity',tasks['similarity'])
    rows,frames=[],[]
    for mode in ['candidate_matched','native_retention','shared_retained']:
        si,ci=matched_columns(source.values,completed.values,mode)
        s,c=source.values[:,si],completed.values[:,ci]
        f=items.copy();f['source_prediction']=predict_similarity(s,source.index,f)
        f['completed_prediction']=predict_similarity(c,source.index,f)
        f['mode']=mode
        for label in ['source','completed']:
            mapped=f.copy();mapped['prediction']=f[label+'_prediction']
            f[label+'_cv_prediction']=cross_validated_mapping(mapped,5).cv_prediction
        frames.append(f)
        for domain,g in f.groupby('dataset'):
            common=np.isfinite(g.source_prediction)&np.isfinite(g.completed_prediction)
            sr=safe_correlation(g.human[common],g.source_prediction[common])
            cr=safe_correlation(g.human[common],g.completed_prediction[common])
            pair=g.copy();pair['prediction']=np.where(common,g.completed_prediction,np.nan)
            rows.append(dict(mode=mode,domain=domain,source_features=s.shape[1],completed_features=c.shape[1],
                             source_r=sr,completed_r=cr,delta_r=cr-sr,coverage=float(common.mean()),
                             **paired_intervals(pair,np.where(common,g.source_prediction,np.nan),200,20261201)))
    # A true no-judging source baseline, both on the matched2356vocabulary and
    # on every feature supported by >3original source objects.
    raw_rows=[]
    for label,ids in [('raw_generation_same2356',list(source.columns)),
                      ('raw_generation_source_supported',sorted(source_supported))]:
        membership={i:set(json.loads(metadata.loc[i,'source_words'])) for i in ids}
        values=np.array([[int(str(word) in membership[i]) for i in ids] for word in source.index],dtype=np.int8)
        assert values.sum(0).min()>3
        f=items.copy();f['prediction']=predict_similarity(values,source.index,f);f['mode']=label
        f=cross_validated_mapping(f,5)
        frames.append(f)
        for domain,g in f.groupby('dataset'):
            raw_rows.append(dict(condition=label,domain=domain,features=len(ids),
                                 pearson_r=safe_correlation(g.human,g.prediction),
                                 coverage=float(np.isfinite(g.prediction).mean())))
    pd.DataFrame(raw_rows).to_csv(args.output/'unjudged_generation_domain_results.csv',index=False)
    pd.concat(frames).to_csv(args.output/'item_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(args.output/'domain_results.csv',index=False)
    write_json(args.output/'manifest.json',dict(complete=True,source_hashes=hashes,
        source_preservation=all(sha256_file(PROJECT/p)==h for p,h in hashes.items()),
        vocabulary=list(source.columns),selection='Frozen2356judgment-pruned source vocabulary; extra unjudged controls explicitly separated',
        interpretation='Added control after sampled comparisons; no production policy adopted',
        implementation_sha256=sha256_file(Path(__file__)),
        outputs={str(p.relative_to(args.output)):sha256_file(p) for p in args.output.rglob('*') if p.is_file()}))


if __name__=='__main__':main()
