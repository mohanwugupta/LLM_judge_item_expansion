import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from semantic_retraining.hybrid_improvements_application import analytic_task_predictions
from semantic_retraining.hybrid_improvements_readouts import IntegrationAdapter


def case():
    x=np.array([[1,0],[1,1],[0,1],[0,1]],float)
    adapter=IntegrationAdapter(x,np.eye(4),rule='context')
    data=pd.DataFrame({'Dataset':['toy']*3,'Premise 1':['a']*3,'Premise 2':['b','c','b'],
        'Premise 3':[np.nan,np.nan,'c'],'Conclusion':['d']*3,'Phenomenon':['Toy']*3,
        'Argument Group':['High','Low','Low'],'source_row':['0','1','2']})
    return adapter,data,list('abcd')


def test_analytic_missingness_keeps_every_original_trial_and_its_reason():
    adapter,data,names=case();items,trials=analytic_task_predictions('phenomena',data,adapter,names)
    assert len(items)==len(trials)==len(data)
    assert np.isfinite(items.prediction.iloc[0]) and items.prediction.iloc[1:].isna().all()
    assert items.prediction_status.tolist()==['defined','zero_likelihood','unsupported_support_size']
    assert trials.source_row.tolist()==data.source_row.tolist()


def test_defined_analytic_scores_are_identical_and_neural_guard_remains_strict():
    from iscci_validation.behavior import predict_task
    adapter,data,names=case()
    with pytest.raises(ValueError,match='Incomplete original trial predictions'):predict_task('phenomena',data,adapter,names,20260804)
    a,b=predict_task('phenomena',data.iloc[:1],adapter,names,20260804)
    aa,bb=analytic_task_predictions('phenomena',data.iloc[:1],adapter,names)
    assert np.array_equal(a.prediction.values,aa.prediction.values)
    assert np.array_equal(b.prediction.values,bb.prediction.values)


def test_unexpected_missing_prediction_for_defined_support_still_fails():
    adapter,data,names=case()
    adapter.get_ft_output=lambda q,c:torch.full((*q.shape,1),float('nan'))
    with pytest.raises(ValueError,match='defined'):analytic_task_predictions('phenomena',data.iloc[:1],adapter,names)


@pytest.mark.parametrize('rule',['context','fixed','adaptive','gate'])
def test_original_scorer_empty_premise_groups_are_supported(rule):
    from semantic_retraining.hybrid_improvements_application import scorer_parity
    from semantic_retraining.unified_expansion import previous
    adapter,data,names=case();adapter.rule=rule
    adapter.parameters=np.full(4,.5) if rule=='adaptive' else np.zeros(4) if rule=='gate' else None
    s=torch.empty((0,2),dtype=torch.long);q=torch.empty((0,1),dtype=torch.long)
    assert adapter.get_ft_output(q,adapter.get_context_rep(s)).shape==(0,1,1)
    assert scorer_parity(adapter,{'phenomena':data.iloc[:1]},names,previous.previous.UPSTREAM).passed.all()


def test_explicit_code_revision_rejects_changed_parent_or_source(tmp_path,monkeypatch):
    from leuven_expansion import stage1_collection as io
    from semantic_retraining import hybrid_improvements_study as study
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    original=tmp_path/'code_registry.json';original.write_text(json.dumps({'files':{}}))
    inputs=tmp_path/'registry.json';inputs.write_text('{}')
    source=tmp_path/'source.py';source.write_text('x=1\n')
    rev=tmp_path/'engineering_revisions/fix/code_registry.json'
    io.freeze(rev,dict(files={str(source):io.sha(source)},parent_code_registry_sha256=io.sha(original),parent_snapshot_hashes={},registry_sha256=io.sha(inputs)))
    io.freeze(tmp_path/'active_code_revision.json',dict(path=str(rev.relative_to(tmp_path)),sha256=io.sha(rev)))
    assert study.active_code_registry_path()==rev
    assert study.freeze_code()['files']=={str(source):io.sha(source)}
    source.write_text('x=2\n')
    with pytest.raises(ValueError):study.freeze_code()
    source.write_text('x=1\n');original.write_text('changed')
    with pytest.raises(ValueError,match='Original code registry changed'):study.freeze_code()
