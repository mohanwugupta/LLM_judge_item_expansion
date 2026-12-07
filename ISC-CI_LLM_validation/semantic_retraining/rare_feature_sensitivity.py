"""No prevalence-cutoff sensitivity; isolated sampler adapter and immutable baseline."""
from contextlib import ExitStack,contextmanager
import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from iscci_validation.dataio import CICODataset
from iscci_validation import training,behavior
from . import full_domain40 as baseline
from .transfer_embeddings import train_context as native_train_context
from summarize_full_domain40 import phenomena_by_model,overview

ROOT=baseline.ROOT
CONFIG=ROOT/'configs/rare_feature_sensitivity.json'
NOTE=ROOT.parent/'docs/iscci_semantic_retraining/NO_PREVALENCE_SENSITIVITY.md'
ORIGINAL_HUMAN=baseline._human
ORIGINAL_REFERENCES=baseline._references
ORIGINAL_REPORT=baseline._report
PARENT_OUTPUT,PARENT_REPORT=baseline.locations()


def config():
    cfg=json.loads(CONFIG.read_text())
    if cfg['minimum_positive_objects']!=1 or cfg['stage1_epochs']!=40 or cfg['context_pairing']!='matched_only':
        raise ValueError('Frozen sensitivity requires nonempty contexts, ISC40 and matched pairs')
    return cfg


def locations():
    cfg=config();return ROOT/cfg['output_directory'],ROOT/cfg['report_directory']


def job_pairs():
    return [(c,c,s) for c in baseline.conditions() for s in config()['seeds']]


def nonempty_contexts(matrix):
    if not np.isin(matrix.values,[0,1]).all():raise ValueError('Binary judgments required; do not fabricate missing values')
    result=matrix.loc[:,matrix.sum(0).gt(0)].astype(np.int8).copy()
    if result.empty:raise ValueError('No positive contexts available')
    return result


def human_matrix():
    counts=pd.read_csv(baseline.UPSTREAM/'data/leuven_dataset/leuven_combined_features_consolidated.csv',index_col=0,encoding='ISO-8859-1')
    return nonempty_contexts(counts.gt(config()['human_rater_cutoff']).astype(np.int8))


class RareFeatureDataset(CICODataset):
    """Native RNG/pools; unavailable second positives become original zero padding."""
    latest_stats=None

    def __init__(self,matrix,*args,**kwargs):
        if matrix.empty or matrix.sum(0).le(0).any():raise ValueError('Cannot sample a task with no positive object')
        super().__init__(matrix,*args,**kwargs)
        self.sampling_stats=dict(requested_one=0,requested_two=0,effective_one=0,effective_two=0,capped_two_to_one=0)
        type(self).latest_stats=self.sampling_stats

    def __getitem__(self,index):
        task=int(np.random.choice(self.df.shape[1]));requested=int(np.random.choice(self.n))
        negative=np.random.permutation(self.task_to_idxs[task]['negative'])
        positive=np.random.permutation(self.task_to_idxs[task]['positive'])
        actual=min(requested,len(positive))
        support=positive[:actual]
        query=np.concatenate([negative,positive[actual:]])
        if actual<self.max_n:support=np.concatenate([support,np.full(self.max_n-actual,len(self.df),dtype=np.int64)])
        if actual>min(self.n):query=np.concatenate([query,np.full(actual-min(self.n),len(self.df),dtype=np.int64)])
        self.sampling_stats['requested_one' if requested==1 else 'requested_two']+=1
        self.sampling_stats['effective_one' if actual==1 else 'effective_two']+=1
        self.sampling_stats['capped_two_to_one']+=int(requested==2 and actual==1)
        return dict(support_x=support,support_y=self.dense_fts[support,task],support_c=np.full(len(support),task),
                    query_x=query,query_y=self.dense_fts[query,task],query_c=np.full(len(query),task))


def prepare():
    output,_=locations()
    if (output/'protocol.json').exists():
        baseline._verify(json.loads((output/'source_hashes.json').read_text()))
        return json.loads((output/'model_registry.json').read_text())
    registry=baseline.prepare()
    sources=dict(json.loads((PARENT_OUTPUT/'source_hashes.json').read_text()))
    sources.update({str(p):baseline.io.sha(p) for p in [CONFIG,NOTE,Path(__file__),ROOT/'run_rare_feature_sensitivity.py',
        PARENT_OUTPUT/'model_registry.json',PARENT_OUTPUT/'protocol.json',PARENT_REPORT/'all_behavior_items.csv.gz']})
    output.mkdir(parents=True,exist_ok=True);(output/'data_matrices').mkdir(exist_ok=True)
    projection=pd.read_csv(PARENT_OUTPUT/'release_projection.csv');indices=projection.original_index.to_numpy(int)
    shutil.copy2(PARENT_OUTPUT/'release_projection.csv',output/'release_projection.csv')
    names=registry['object_names'];coverage=[]
    for condition,spec in baseline.conditions().items():
        if condition=='human':raw=human_matrix()
        else:
            raw=pd.read_csv(spec['matrix'],index_col=0).iloc[indices].copy();raw.index=names
        matrix=nonempty_contexts(raw)
        if list(matrix.index)!=names:raise ValueError('Original target object order changed')
        matrix.to_csv(output/'data_matrices'/f'{condition}.csv')
        counts=matrix.sum(0);singletons=int(counts.eq(1).sum())
        old=pd.read_csv(PARENT_OUTPUT/'data_matrices'/f'{condition}.csv',index_col=0).astype(np.int8)
        if not old.columns.isin(matrix.columns).all() or not np.array_equal(matrix.loc[:,old.columns],old):
            raise ValueError('Removing a cutoff must not change existing assignments')
        coverage.append(dict(condition=condition,stage2_objects=len(matrix),context_features=matrix.shape[1],
            filtered_context_features=old.shape[1],singleton_features=singletons,
            two_positive_features=int(counts.eq(2).sum()),three_positive_features=int(counts.eq(3).sum()),
            positive_cells=int(matrix.values.sum()),empty_objects=int(matrix.sum(1).eq(0).sum()),
            excluded_zero_positive_columns=int(raw.sum(0).eq(0).sum()),
            expected_one_shot_fraction=.5+.5*singletons/matrix.shape[1],
            nominal_training_episodes_per_feature=400*1024/matrix.shape[1],
            luna_features_before_stage2_filter=raw.shape[1] if condition!='human' else None,
            luna_retained_fraction=matrix.shape[1]/raw.shape[1] if condition!='human' else None))
    baseline.io.freeze(output/'model_registry.json',registry)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    protocol=dict(config=config(),stage1='Reuse identical52 epoch40 encoders; no Stage1 retraining',
        downstream_settings=baseline.SETTINGS,sampler='RareFeatureDataset',sampler_sha256=baseline.io.sha(Path(__file__)),
        support_policy='Cap requested shots at distinct positive availability; preserve zero support/query padding; no replacement or fabricated labels',
        unchanged_eligible_tasks='Episode arrays and RNG exactly match native sampler whenever at least2 positives exist',
        zero_positive_exclusion='No available positive support; never convert absence into a positive',
        confounds='More feature classes dilute fixed episode budget and change effective one/two-shot mix; not a unique causal estimate of rare-feature content',
        human_rater_cutoff_unchanged=3,projection='Same released293-row projection and verified-object sensitivity',
        comparisons='Same original human tasks, probes, scoring, folds, uncertainties; paired contrasts against filtered source/seed matches',
        no_paid_calls=True,source_only_zero_caveat=True,original_parent_protocol=baseline.io.sha(PARENT_OUTPUT/'protocol.json'))
    baseline.io.freeze(output/'protocol.json',protocol)
    sources.update({str(p):baseline.io.sha(p) for p in (output/'data_matrices').glob('*.csv')})
    sources[str(output/'release_projection.csv')]=baseline.io.sha(output/'release_projection.csv')
    baseline.io.freeze(output/'source_hashes.json',sources)
    baseline.io.atomic_json(output/'status.json',dict(stage='prepared',complete=False,matched_models=52))
    return registry


def _train_context(matrix,activations,object_ids,a,b,seed,directory,provenance,**kwargs):
    provenance={**provenance,'sampler_policy':config()['support_policy'],
        'sampler_sha256':baseline.io.sha(Path(__file__)),'minimum_positive_objects':1}
    RareFeatureDataset.latest_stats=None
    result=native_train_context(matrix,activations,object_ids,a,b,seed,directory,provenance,**kwargs)
    if not result.get('reused') and RareFeatureDataset.latest_stats is not None:
        baseline.io.freeze(Path(directory)/'sampling_counts.json',RareFeatureDataset.latest_stats)
    return result


def _references():
    # Original reference models keep their original385-context human matrix.
    with patch.object(baseline,'_human',ORIGINAL_HUMAN):yield from ORIGINAL_REFERENCES()


def _report(report):
    ORIGINAL_REPORT(report)
    path=report/'RESULTS.md'
    text=path.read_text().replace('native context filtering','no prevalence cutoff beyond nonempty contexts, with capped-support sampling')
    path.write_text(text)


@contextmanager
def adapted_pipeline():
    with ExitStack() as stack:
        for attr,value in dict(config=config,locations=locations,prepare=prepare,
                               _references=_references,_report=_report,RETENTION_NOTE=NOTE,train_context=_train_context).items():
            stack.enter_context(patch.object(baseline,attr,value))
        stack.enter_context(patch.object(training,'CICODataset',RareFeatureDataset))
        stack.enter_context(patch.object(behavior,'phenomenon_statistics',phenomena_by_model))
        yield


def compare_filtered(workers=2):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import multiprocessing
    from .human_evaluation import contrast_job
    output,report=locations();destination=report/'filtered_comparison';destination.mkdir(exist_ok=True)
    marker=destination/'manifest.json'
    if marker.exists():
        for n,h in json.loads(marker.read_text())['files'].items():
            if baseline.io.sha(destination/n)!=h:raise ValueError('Completed comparison changed')
        return
    columns=['condition','seed','task','dataset','item_id','cluster_id','human','prediction','paper_selected','cv_prediction']
    frames=[]
    for label,source in [('nonempty',report),('filtered',PARENT_REPORT)]:
        f=pd.read_csv(source/'all_behavior_items.csv.gz',usecols=columns,low_memory=False)
        f=f[(f.task!='phenomena')&f.condition.isin(baseline.conditions())].copy()
        f['condition']=f.condition+'::'+label;frames.append(f)
    combined=pd.concat(frames,ignore_index=True);results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[]
        for c in baseline.conditions():
            pair=[c+'::nonempty',c+'::filtered']
            futures.append(pool.submit(contrast_job,combined[combined.condition.isin(pair)],pair,2000,20261207))
        for future in as_completed(futures):results.append(future.result())
    pd.concat(results,ignore_index=True).to_csv(destination/'paired_original_metric_contrasts.csv',index=False)
    a=overview(pd.read_csv(report/'statistics/summary.csv'));b=overview(pd.read_csv(PARENT_REPORT/'statistics/summary.csv'))
    a.merge(b,on='condition',suffixes=('_nonempty','_filtered')).to_csv(destination/'all_task_overview_comparison.csv',index=False)
    (destination/'README.md').write_text('Paired condition/seed/item contrasts use unchanged original paper statistics. For thematic/nonmonotonicity, paper_statistic is argument2 preference, NOT directional accuracy. Overview directional agreements are separately labeled. Macros are descriptive dataset averages. No epochs or thresholds selected from these results.\n')
    baseline.io.freeze(marker,dict(complete=True,files={p.name:baseline.io.sha(p) for p in destination.iterdir() if p.is_file()}))
    baseline._verify(json.loads((output/'source_hashes.json').read_text()))


def main(argv=None):
    parser=argparse.ArgumentParser(description='ISC40 matched ISC-CI without a context-prevalence cutoff')
    parser.add_argument('--stage',choices=['plan','prepare','train','evaluate','all'],default='plan')
    parser.add_argument('--workers',type=int,default=2);args=parser.parse_args(argv)
    if args.stage=='plan':print(json.dumps(dict(config=config(),matched_jobs=len(job_pairs()))));return 0
    if args.stage=='prepare':prepare();return 0
    prepare()
    with adapted_pipeline():
        if args.stage in ['train','all']:baseline.train()
        if args.stage in ['evaluate','all']:baseline.evaluate(args.workers)
    if args.stage in ['evaluate','all']:
        output,_=locations()
        baseline.io.atomic_json(output/'status.json',dict(stage='comparing_filtered',complete=False,models=52))
        compare_filtered(args.workers)
        output,report=locations()
        baseline.io.atomic_json(output/'status.json',dict(stage='complete',complete=True,models=52,report=str(report)))
    return 0
