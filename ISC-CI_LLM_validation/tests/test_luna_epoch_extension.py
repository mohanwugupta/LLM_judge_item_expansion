import numpy as np
import pytest
import torch

from semantic_retraining import luna_epoch_extension as extension


def small_model():
    from leuven_expansion.luna_automated_training import original_models
    return original_models().ISCModel(device='cpu',num_output=10)


def test_frozen_scope_and_prespecified_checkpoints():
    assert len(extension.registry())==13
    assert extension.EPOCHS==[30,40,50,60,70]
    assert extension.SEEDS==[0,1,2,3]
    assert extension.HUMAN in extension.registry()
    assert sum(c.startswith('v4_source') for c in extension.registry())==6


def test_diagnostics_match_native_metrics_without_changing_rng_or_parameters():
    torch.manual_seed(2);model=small_model()
    x=[torch.rand(70,350),torch.rand(70,36)];y=torch.randint(0,2,(70,10)).float()
    before={k:v.clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone();nrng=np.random.get_state()
    with torch.no_grad():
        logits=model(x,take_sigmoid=False);p=torch.sigmoid(logits)
        expected=float(model.loss_fn(logits,y))
        recall=float((p[y>.5]>.5).float().mean())
    result=extension.diagnostics(model,x,y,5)
    assert result['true_bce']==pytest.approx(expected,abs=1e-7)
    assert result['pooled_positive_recall']==pytest.approx(recall,abs=1e-7)
    assert torch.equal(torch.get_rng_state(),rng)
    assert np.array_equal(np.random.get_state()[1],nrng[1])
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())


def test_segmented_training_is_bitwise_native_training():
    torch.manual_seed(9);a=small_model()
    torch.manual_seed(9);b=small_model();b.metrics=[]
    x=[torch.eye(350)[:70],torch.eye(36)[torch.arange(70)%36]]
    y=torch.zeros(70,10);y[:,0]=1;y[::2,7]=1
    np.random.seed(5);a.train(x,y,epochs=3,batch_size=64)
    np.random.seed(5)
    for _ in range(3):
        b.train(x,y,epochs=1,batch_size=64)
        extension.diagnostics(b,x,y,5)
    extension.assert_parity(b.state_dict(),a.state_dict())


def test_resume_restores_adam_and_both_rng_states_exactly(tmp_path):
    torch.manual_seed(7);a=small_model();a.metrics=[]
    x=[torch.eye(350)[:70],torch.eye(36)[torch.arange(70)%36]];y=torch.zeros(70,10);y[:,2]=1
    np.random.seed(18);a.train(x,y,epochs=1)
    path=tmp_path/'resume.pt'
    extension.save_resume(path,a,1,[{'epoch':1}],signature='fixture')
    a.train(x,y,epochs=2)
    b=small_model();b.metrics=[]
    epoch,history=extension.restore_resume(path,b,signature='fixture')
    assert epoch==1 and history==[{'epoch':1}]
    b.train(x,y,epochs=2)
    extension.assert_parity(a.state_dict(),b.state_dict())
    with pytest.raises(ValueError,match='signature'):
        extension.restore_resume(path,b,signature='changed')


def test_epoch30_gate_rejects_any_weight_change():
    a={'weight':torch.zeros(2)};b={'weight':torch.zeros(2)}
    extension.assert_parity(a,b)
    b['weight'][0]=1e-8
    with pytest.raises(ValueError,match='parity'):
        extension.assert_parity(a,b)


def test_labels_keep_explicit_thresholds():
    assert 'Original threshold (>0)' in extension.label('v4_source_v3_1_B_locked')
    assert 'Stricter threshold (>=1)' in extension.label('v4_source_v3_1_C_calibrated')


def test_epoch_comparisons_are_paired_over_the_same_items_and_seeds():
    import pandas as pd
    frame=pd.DataFrame([dict(group='hub:fixture',seed=s,item=str(i),variant=0,epoch=e,correct=v)
        for s in [0,1] for e,values in [(30,[1,0,0]),(70,[1,1,0])]
        for i,v in enumerate(values)])
    result=extension.epoch_differences(frame,['fixture'],[30,70],repetitions=50)
    assert result.iloc[0]['mean']==pytest.approx(1/3)
    assert result.iloc[0]['epoch']==70 and result.iloc[0]['condition']=='fixture'
    with pytest.raises(ValueError):
        extension.epoch_differences(frame.iloc[:-1],['fixture'],[30,70],repetitions=50)


def test_milestone_export_preserves_rng_and_enforces_native_prediction_parity(tmp_path):
    import json
    from leuven_expansion import luna_automated as auto
    from semantic_retraining import luna_stage1_figures as figures
    model=small_model();reference=tmp_path/'previous.pt'
    torch.save(model.state_dict(),reference)
    variants=json.loads((extension.v4.OLD_REPORT/'source_data/mapping_variants.json').read_text())
    trials=figures.original_trials(figures.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
    before=torch.get_rng_state().clone();np_before=np.random.get_state()
    folder=tmp_path/'seed_0'
    extension._milestone(model,folder,'fixture',0,30,trials,variants,auto.canonical_objects(),reference)
    assert torch.equal(torch.get_rng_state(),before)
    assert np.array_equal(np.random.get_state()[1],np_before[1])
    saved=torch.load(folder/'epoch_030/model.pt',weights_only=True)
    extension.assert_parity(saved,model.state_dict())
    assert json.loads((folder/'epoch30_parity.json').read_text())['bitwise']
    import pandas as pd
    predictions=pd.read_csv(folder/'epoch_030/triplet_predictions.csv.gz')
    assert len(predictions)==234*4 and not predictions.duplicated(['variant','item']).any()


def test_semantic_report_with_explicit_reused_checkpoint_fixture(tmp_path,monkeypatch):
    import json
    import pandas as pd
    from leuven_expansion import luna_automated as auto
    from leuven_expansion.luna_automated_training import original_models
    monkeypatch.setattr(extension,'registry',lambda:{extension.HUMAN:{}})
    monkeypatch.setattr(extension,'SEEDS',[0,1])
    monkeypatch.setattr(extension,'EPOCHS',[30,70])
    monkeypatch.setenv('MPLCONFIGDIR','/private/tmp/iscci-compression-mpl')
    output=tmp_path/'artifacts';output.mkdir();(output/'source_hashes.json').write_text('{}')
    variants=json.loads((extension.v4.OLD_REPORT/'source_data/mapping_variants.json').read_text())
    trials=extension.figures.original_trials(extension.figures.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
    for seed in [0,1]:
        baseline=extension.v4.OLD_RUN/f'training/{extension.HUMAN}/seed_{seed}/model.pt'
        model=original_models().ISCModel(device='cpu');model.load_state_dict(torch.load(baseline,weights_only=True))
        folder=output/'training'/extension.HUMAN/f'seed_{seed}'
        for epoch in [30,70]:
            extension._milestone(model,folder,extension.HUMAN,seed,epoch,trials,variants,auto.canonical_objects(),baseline)
        pd.DataFrame([dict(epoch=e,pooled_positive_recall=.9,semantic_positive_recall=.9,
            auxiliary_positive_recall=.9,pooled_positive_precision=.9,semantic_positive_precision=.9,
            true_bce=.001) for e in [0,30,70]]).to_csv(folder/'learning_curves.csv',index=False)
        (folder/'complete.json').write_text(json.dumps(dict(epoch30_parity=True,
            files={str(p.relative_to(folder)):extension.io.sha(p) for p in folder.rglob('*') if p.is_file()})))
    report=tmp_path/'report'
    extension.summarize(output,report)
    result=pd.read_csv(report/'human_triplet_summary.csv')
    assert set(result.epoch)=={30,70} and set(result.variant)=={0,1,2,3}
    assert len(pd.read_csv(report/'epoch30_prediction_parity.csv'))==2
    assert (report/'human_agreement_to_70.png').stat().st_size>10000
    assert (report/'learning_to_70.png').stat().st_size>10000
    assert json.loads((report/'semantic_manifest.json').read_text())['epoch30_weight_and_prediction_parity']
