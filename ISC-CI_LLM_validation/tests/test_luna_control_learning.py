import numpy as np
import pytest
import torch

from semantic_retraining.luna_control_learning import (
    remap_targets, size_predictions, make_control, train_epoch, registry,
    condition_contrast,
    noisy_scores,
)


def test_targets_move_only_original_size_outputs_and_preserve_source():
    y=torch.zeros(7,2896);y[::2,2541]=1;y[1::2,2542]=1
    before=y.clone();out=remap_targets(y,23)
    assert out.shape==(7,378)
    assert torch.equal(out[:,23:25],y[:,2541:2543])
    assert out.sum()==7 and torch.equal(y,before)
    y[0,5]=1
    with pytest.raises(ValueError):remap_targets(y,23)


def test_size_predictions_match_full_native_forward_and_preserve_weights():
    from leuven_expansion.luna_automated_training import original_models
    models=original_models();torch.manual_seed(5)
    m=models.ISCModel(device='cpu',num_output=378,num_tasks=5)
    x=[torch.rand(70,350),torch.rand(70,5)]
    before={k:v.clone() for k,v in m.state_dict().items()}
    with torch.no_grad():expected=m(x)[:,23:25]
    assert torch.allclose(size_predictions(m,x,23),expected,atol=1e-7,rtol=1e-6)
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())


def test_native_epoch_update_parity_including_literal_transfer_quirks():
    from leuven_expansion.luna_automated_training import original_models
    models=original_models();torch.manual_seed(3)
    base=models.ISCModel(device='cpu',num_output=378)
    torch.manual_seed(8);a=make_control(models,base.state_dict(),5)
    torch.manual_seed(8);b=models.ISCModel(device='cpu',num_output=378,num_tasks=5)
    b.load_old_model_weights(base.state_dict(),use_old_size_starting_point=True)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    x=[torch.rand(70,350),torch.rand(70,5)];y=torch.randint(0,2,(70,378)).float()
    protected={k:v.clone() for k,v in base.state_dict().items()}
    np.random.seed(7);train_epoch(a,x,y)
    np.random.seed(7);b.train(x,y,epochs=1,batch_size=64)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    assert all(torch.equal(v,protected[k]) for k,v in base.state_dict().items())


def test_registry_includes_six_v4_six_parents_human_and_released_four_seeds():
    r=registry()
    assert len(r)==14 and all(len(p)==4 for p in r.values())
    assert 'human' in r and 'released' in r
    assert sum(c.startswith('v4_source') for c in r)==6


def test_original_interference_contrast_sign():
    import pandas as pd
    f=pd.DataFrame([
        dict(block_type=b,size_condition=s,cat_condition=c,value=v)
        for b,vals in [('blocked',[4,1]),('interleaved',[2,1])]
        for s in ['s_ma','s_ms'] for c,v in zip(['c_ma','c_ms'],vals)])
    result=condition_contrast(f,'value')
    assert result==dict(blocked=3.,interleaved=1.,difference=2.)


def test_noise_uses_separate_unclipped_output_draws_for_rt_and_choice():
    p=torch.tensor([[.2,.8],[.8,.2]])
    target=torch.tensor([[0.,1.],[1.,0.]])
    generator=torch.Generator().manual_seed(9)
    errors,choices=noisy_scores(p,target,generator)
    generator=torch.Generator().manual_seed(9)
    a=p+torch.randn(p.shape,generator=generator)*1.2
    b=p+torch.randn(p.shape,generator=generator)*1.175
    assert torch.equal(errors,(a-target).abs().mean(1))
    assert torch.equal(choices,b)
    assert (torch.cat([a,b])<0).any() or (torch.cat([a,b])>1).any()


def test_report_end_to_end_on_explicit_synthetic_fixture(tmp_path,monkeypatch):
    import itertools
    import json
    import pandas as pd
    from semantic_retraining import luna_control_learning as c
    monkeypatch.setattr(c,'registry',lambda:{'fixture':{0:tmp_path/'unused'}})
    monkeypatch.setenv('MPLCONFIGDIR','/private/tmp/iscci-compression-mpl')
    (tmp_path/'source_hashes.json').write_text('{}')
    (tmp_path/'protocol.json').write_text('{}')
    folder=tmp_path/'experiments/fixture/seed_0'
    folder.mkdir(parents=True)
    (folder/'geometry.json').write_text(json.dumps(dict(within=.1,across=.9,difference=-.8)))
    for kind in ['blocked','interleaved']:
        (folder/kind).mkdir()
        pd.DataFrame(dict(x=[0,1,8,9],y=[.5,.6,.7,.8],color=['across']*4)).to_csv(folder/kind/'orthogonality_curve.csv',index=False)
    (folder/'behavior').mkdir()
    (folder/'behavior/complete.json').write_text(json.dumps(dict(criterion_reached=True)))
    rng=np.random.default_rng(4);rows=[]
    for repeat,block,size,cat in itertools.product(range(8),['blocked','interleaved'],['s_ma','s_ms'],['c_ma','c_ms']):
        rows.append(dict(repeat=repeat,block_type=block,size_condition=size,cat_condition=cat,
            rt=float(rng.uniform(.2,.8)),error=float(rng.uniform(0,1))))
    pd.DataFrame(rows).to_csv(folder/'behavior/noisy_predictions.csv.gz',index=False)
    destination=tmp_path/'report'
    c.compare(tmp_path,destination)
    result=pd.read_csv(destination/'summary.csv')
    assert set(result.measure)=={'rt','error'} and (result.seeds==1).all()
    assert np.isfinite(result.select_dtypes('number')).all().all()
    assert (destination/'human_agreement.png').stat().st_size>10000
    assert len(list((destination/'original_statistics').glob('*.csv')))==8
    assert json.loads((destination/'manifest.json').read_text())['complete']
    with pytest.raises(ValueError,match='Preserve'):
        c.compare(tmp_path,destination)
