import numpy as np
import pandas as pd
import pytest
import torch
from unittest.mock import patch

from semantic_retraining.capacity_exposure import (
    initialize, fit, restore, feature_probe_plan, feature_predictions,
    summarize_features, frozen_inputs, config,
)
from semantic_retraining.rare_feature_sensitivity import RareFeatureDataset
from iscci_validation import training


def fixture():
    matrix=pd.DataFrame({'single':[1,0,0,0,0,0],'shared':[1,1,1,1,0,0]},index=list('ABCDEF'),dtype=np.int8)
    embedding=torch.cat([torch.from_numpy(np.random.default_rng(2).random((6,64),dtype=np.float32)),torch.zeros(1,64)])
    return matrix,embedding


def test_original128_training_weights_metrics_and_frozen_padding_are_exact():
    x,e=fixture();torch.set_num_threads(1)
    with patch.object(training,'CICODataset',RareFeatureDataset):
        old,metrics,_=training.train_model(x,e,0,3,16,8,.001,.5)
    new,actual=fit(x,e,0,128,3,episodes=16,batch_size=8)
    assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())
    pd.testing.assert_frame_equal(metrics,actual)
    assert torch.equal(new.input_to_independent.weight,e)
    assert not new.input_to_independent.weight.requires_grad


@pytest.mark.parametrize('width',[128,512])
def test_resumed_longer_run_has_exact_uninterrupted_prefix_and_final_parity(tmp_path,width):
    x,e=fixture();torch.set_num_threads(1)
    whole,a=fit(x,e,0,width,4,episodes=16,batch_size=8)
    fit(x,e,0,width,2,episodes=16,batch_size=8,directory=tmp_path,milestones=[2])
    resumed,b=fit(x,e,0,width,4,episodes=16,batch_size=8,resume=tmp_path/'epoch_0002/training_state.pt')
    assert all(torch.equal(v,resumed.state_dict()[k]) for k,v in whole.state_dict().items())
    pd.testing.assert_frame_equal(a,b)
    restored,record=restore(tmp_path/'epoch_0002/training_state.pt',x,e,0,width)
    assert record['epoch']==2 and restored.context_to_dependent.out_features==width
    with pytest.raises(ValueError):restore(tmp_path/'epoch_0002/training_state.pt',x,e,1,width)
    state_path=tmp_path/'epoch_0002/training_state.pt'
    with state_path.open('ab') as stream:stream.write(b'corruption')
    with pytest.raises(ValueError,match='hash changed'):restore(state_path,x,e,0,width)


def test_feature_probe_does_not_change_rng_or_duplicate_singleton_support():
    x,e=fixture();np.random.seed(42);before=np.random.get_state()
    plan=feature_probe_plan(x,19)
    assert np.array_equal(before[1],np.random.get_state()[1])
    assert plan==feature_probe_plan(x,19)
    for row in plan:
        support=row['support'];real=[v for v in support if v<6]
        assert len(real)==len(set(real))
        if row['feature_index']==0:assert support==[0,6]
    predicted=feature_predictions(initialize(e,2,0,128),x,plan,batch_size=2)
    singleton=predicted[predicted.prevalence==1]
    assert (singleton.query_tp+singleton.query_fn).eq(0).all()
    assert (singleton.query_tn+singleton.query_fp).eq(5).all()
    summary=summarize_features(predicted)
    assert summary[(summary.stratum=='singleton')&(summary.location=='query')].recall.isna().all()


def test_pilot_is_single_seed_and_has_four_factorial_cells():
    c=config()
    assert c['seed']==0 and c['widths']==[128,512] and c['epochs']==[400,1600]
    assert c['condition']=='v4_source_v3_1_B_locked' and c['expected_features']==12434
    assert c['training']['episodes_per_epoch']==1024


def test_all_task_and_learning_figures_render_without_training(tmp_path,monkeypatch):
    from semantic_retraining import capacity_exposure as pilot
    monkeypatch.setenv('MPLCONFIGDIR','/private/tmp/iscci-compression-mpl')
    out=tmp_path/'out';report=tmp_path/'report';(report/'statistics').mkdir(parents=True)
    monkeypatch.setattr(pilot,'locations',lambda:(out,report))
    cfg=config();labels=[f'd{w}_e{e:04d}' for w in cfg['widths'] for e in cfg['human_evaluation_epochs']]
    labels += ['released_seed0','human_no_cutoff_seed0'];rows=[];features=[]
    for label in labels:
        for task in ['induction','similarity','asymmetry','context','thematic','nonmonotonicity']:
            rows.append(dict(condition=label,task=task,metric='pearson_r' if task in ['induction','similarity'] else 'directional_agreement',mean=.5,ci_low=.3,ci_high=.7))
    for w in cfg['widths']:
        d=out/f'training/d{w}/epoch_1600';d.mkdir(parents=True)
        pd.DataFrame({'epoch':[0,1],'loss':[2.,1.]}).to_csv(d/'training_metrics.csv',index=False)
        for epoch in cfg['human_evaluation_epochs']:
            for stratum in ['singleton','shared>=2']:
                for location in ['support','query']:
                    features.append(dict(width=w,epoch=epoch,requested=1,stratum=stratum,location=location,precision=.5,recall=.5))
    pd.DataFrame(rows).to_csv(report/'statistics/summary.csv',index=False)
    pd.DataFrame(features).to_csv(report/'feature_prevalence_summary.csv',index=False)
    pilot.render_report(report)
    for name in ['capacity_exposure_learning.png','all_human_tasks.png','RESULTS.md','human_task_overview.csv']:
        assert (report/name).stat().st_size>100
