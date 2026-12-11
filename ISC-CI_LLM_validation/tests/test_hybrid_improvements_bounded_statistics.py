import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest


def test_compact_statistics_preserve_predictions_and_paired_resampling(tmp_path,monkeypatch):
    from semantic_retraining.hybrid_improvements_analysis import read_statistical_items
    from semantic_retraining.foundations_completion_math import paired_difference
    rows=[];rng=np.random.default_rng(6)
    for condition in ['a','b']:
        for seed in range(4):
            for item in range(8):
                rows.append(dict(family=condition,draw=-1,seed=seed,task='similarity',dataset='toy',
                    item_id='item'+str(item),cluster_id='cluster'+str(item),human=float(item),prediction=float(item)+rng.normal(),paper_selected=True,unused_text='x'*10000))
    path=tmp_path/'items.csv.gz';pd.DataFrame(rows).to_csv(path,index=False)
    full=pd.read_csv(path);original=pd.read_csv
    def small_chunks(*args,**kwargs):kwargs['chunksize']=3;return original(*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',small_chunks);compact=read_statistical_items(path)
    assert 'unused_text' not in compact
    assert np.array_equal(full.prediction.values,compact.prediction.values)
    assert compact.memory_usage(deep=True).sum()<full.memory_usage(deep=True).sum()/5
    a=paired_difference(full,'a','b',draws=100);b=paired_difference(compact,'a','b',draws=100)
    for k in ['difference','ci_low','ci_high','p_centered_bootstrap']:assert np.isclose(a[k],b[k],atol=1e-12)


def test_no_conditional_variants_does_not_reload_full_observations(tmp_path,monkeypatch):
    from semantic_retraining import hybrid_improvements_analysis as analysis,hybrid_improvements_study as study
    monkeypatch.setattr(study,'OUTPUT',tmp_path/'output');monkeypatch.setattr(study,'REPORT',tmp_path/'report');study.OUTPUT.mkdir();study.REPORT.mkdir()
    def forbidden(*args,**kwargs):raise AssertionError('No baseline reload without conditional models')
    monkeypatch.setattr(analysis,'read_statistical_items',forbidden)
    analysis.conditional_summary()
    assert pd.read_csv(study.REPORT/'conditional_statistics.csv').empty


def test_statistical_csv_parser_uses_bounded_chunks(tmp_path,monkeypatch):
    from semantic_retraining.hybrid_improvements_analysis import read_statistical_items
    frame=pd.DataFrame(dict(family=['a','b'],draw=[-1,-1],seed=[0,0],task=['similarity']*2,dataset=['toy']*2,
        item_id=['i0','i1'],cluster_id=['c0','c1'],human=[1.,2.],prediction=[1.1,2.2],paper_selected=[True,False]))
    path=tmp_path/'items.csv.gz';frame.to_csv(path,index=False);original=pd.read_csv;calls=[]
    def spy(*args,**kwargs):calls.append(kwargs);return original(*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',spy);loaded=read_statistical_items(path)
    assert calls[0].get('chunksize',0)>0
    assert loaded.paper_selected.tolist()==[True,False]


def test_budget_preserves_historical_peak_and_cpu_across_processes(tmp_path,monkeypatch):
    from semantic_retraining import hybrid_improvements_execution as execution,hybrid_improvements_study as study
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(execution,'_LAST_CPU',0.)
    (tmp_path/'resource_progress.json').write_text(json.dumps(dict(cpu_seconds=100.,disk_bytes=0,peak_rss_bytes=10_000_000_000)))
    unit=1 if execution.sys.platform=='darwin' else 1024
    monkeypatch.setattr(execution.resource,'getrusage',lambda *_:SimpleNamespace(ru_maxrss=100_000_000/unit,ru_utime=5.,ru_stime=1.))
    record=execution.budget()
    assert record['cpu_seconds']==106 and record['max_observed_rss_bytes']==10_000_000_000
    assert record['prior_memory_limit_exceeded'] and record['peak_rss_bytes']==100_000_000
    monkeypatch.setattr(execution.resource,'getrusage',lambda *_:SimpleNamespace(ru_maxrss=7_000_000_000/unit,ru_utime=5.,ru_stime=1.))
    with pytest.raises(ValueError,match='resource ceiling'):execution.budget()


def test_direct_interaction_statistics_match_original_numeric_arrays(tmp_path,monkeypatch):
    from semantic_retraining import hybrid_improvements_analysis as analysis,hybrid_improvements_study as study
    from semantic_retraining.foundations_math import factorial_bootstrap
    output=tmp_path/'output';report=tmp_path/'report';(output/'statistics').mkdir(parents=True);report.mkdir()
    monkeypatch.setattr(study,'OUTPUT',output);monkeypatch.setattr(study,'REPORT',report)
    rng=np.random.default_rng(9);human=np.arange(8.);aa=human+rng.normal(size=(4,8))
    cells=[human+rng.normal(size=(3,4,8)) for _ in range(3)];rows=[]
    for family,values in zip(['native_intact_intact_Q0','native_degraded_intact_Q0','native_intact_degraded_Q0','native_degraded_degraded_Q0'],[aa]+cells):
        for draw in ([-1] if values.ndim==2 else range(3)):
            array=values if values.ndim==2 else values[draw]
            for seed in range(4):
                for item in range(8):rows.append(dict(family=family,draw=draw,seed=seed,task='similarity',dataset='toy',item_id='i'+str(item),cluster_id='c'+str(item),human=human[item],prediction=array[seed,item],paper_selected=True,unused_text='irrelevant'))
    pd.DataFrame(rows).to_csv(output/'statistics/all_items.csv.gz',index=False);analysis.interactions();result=pd.read_csv(report/'direct_interactions.csv')
    row=result[result.metric.eq('pearson')&result.prefix.eq('native')&result.mechanism.eq('Q0')&result.level.eq('degraded')].iloc[0]
    expected=factorial_bootstrap(aa,*cells,human,np.array(['c'+str(i) for i in range(8)]))
    for key in ['interaction','ci_low','ci_high']:assert np.isclose(row[key],expected[key],atol=1e-12)
