import numpy as np
import pytest
import torch


def test_partial_null_respects_constraints_and_stops_at_target():
    from semantic_retraining.hybrid_improvements_environments import partial_null
    x=np.array([[1,0,1,0],[0,1,0,1],[1,0,0,1],[0,1,1,0]],bool)
    y,a=partial_null(x,np.zeros_like(x),np.ones_like(x),np.ones(4,int),np.zeros(4,int),np.zeros(4,int),.125,3,max_proposals=1000)
    assert np.array_equal(x.sum(0),y.sum(0)) and np.array_equal(x.sum(1),y.sum(1))
    assert a['movement']>=.125 and a['accepted_swaps']>0


def test_pooling_model_native_parity_frozen_encoder_and_checkpoint(tmp_path):
    from semantic_retraining.hybrid_improvements_training import PoolingModel,save_state,restore_state
    from iscci_validation.modeling import initialize_model
    e=torch.rand(6,64);e[-1]=0
    native=initialize_model(4,e,2);m=PoolingModel(4,e,2,'native');m.load_state_dict(native.state_dict())
    s=torch.tensor([[1,2],[0,5]])
    assert torch.equal(m.get_context_rep(s),native.get_context_rep(s))
    p=PoolingModel(4,e,2,'product');before=p.input_to_independent.weight.clone()
    opt=torch.optim.Adam(p.parameters());c=p.get_context_rep(s);c.sum().backward();opt.step()
    assert torch.equal(before,p.input_to_independent.weight)
    path=tmp_path/'state.pt';save_state(path,p,opt,2,{'id':'test'},[])
    q=PoolingModel(4,e,2,'product');o=torch.optim.Adam(q.parameters());state=restore_state(path,q,o,{'id':'test'})
    assert state['epoch']==2 and all(torch.equal(a,b) for a,b in zip(p.parameters(),q.parameters()))
    with pytest.raises(ValueError):restore_state(path,q,o,{'id':'other'})


def test_query_adapter_exact_existing_hybrid_parity_and_frozen_weights():
    from semantic_retraining.hybrid_improvements_readouts import QueryAdapter
    from semantic_retraining.foundations_math import PosteriorHybrid
    from iscci_validation.modeling import initialize_model
    x=np.array([[1,0],[1,1],[0,1],[1,1]],float);e=torch.rand(5,64);e[-1]=0
    m=initialize_model(2,e,0);before={k:v.clone() for k,v in m.state_dict().items()}
    a=PosteriorHybrid(m,x,['a','b'],['a','b']);b=QueryAdapter(m,x,['a','b'],['a','b'])
    s=torch.tensor([[0,4],[0,1]]);q=torch.tensor([[0,1,4],[1,2,4]])
    assert torch.equal(a.get_ft_output(q,a.get_context_rep(s)),b.get_ft_output(q,b.get_context_rep(s)))
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    with pytest.raises(ValueError):QueryAdapter(m,x,['a','b'],['b','a'])


def test_pooling_resume_matches_uninterrupted_native_prefix(tmp_path):
    import pandas as pd
    from semantic_retraining.hybrid_improvements_training import fit_pooling
    from semantic_retraining.capacity_exposure import fit
    x=pd.DataFrame(np.ones((6,3),dtype=np.int8));e=torch.rand(7,64);e[-1]=0
    a,_=fit(x,e,2,128,2,episodes=128)
    b,_=fit_pooling(x,e,2,'native',tmp_path,epochs=1,episodes=128,milestones=(1,))
    c,_=fit_pooling(x,e,2,'native',tmp_path,epochs=2,episodes=128,milestones=(1,2))
    assert all(torch.equal(v,c.state_dict()[k]) for k,v in a.state_dict().items())


def test_three_premise_evaluation_is_explicit_out_of_training_domain():
    from semantic_retraining.hybrid_improvements_math import pooled_input
    z=torch.ones(5,64);z[-1]=0
    p=pooled_input(z,torch.tensor([[0,1,2]]),'product')
    assert p.shape==(1,129) and p[0,-1]==1.5


def test_product_pooling_resume_is_exact_and_tampering_stops_it(tmp_path):
    import pandas as pd
    from semantic_retraining.hybrid_improvements_training import fit_pooling
    x=pd.DataFrame(np.ones((6,3),dtype=np.int8));e=torch.rand(7,64);e[-1]=0
    a,_=fit_pooling(x,e,3,'product',tmp_path/'full',epochs=2,episodes=128,milestones=(1,2))
    fit_pooling(x,e,3,'product',tmp_path/'split',epochs=1,episodes=128,milestones=(1,))
    b,_=fit_pooling(x,e,3,'product',tmp_path/'split',epochs=2,episodes=128,milestones=(1,2))
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    p=tmp_path/'split/epoch_0002/state.pt';p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError):fit_pooling(x,e,3,'product',tmp_path/'split',epochs=2,episodes=128)


def test_integration_and_collision_synthetics(tmp_path,monkeypatch):
    from semantic_retraining import hybrid_improvements_study as s
    from semantic_retraining.hybrid_improvements_integration import synthetic
    from semantic_retraining.hybrid_improvements_pooling import synthetic as collisions,supports
    monkeypatch.setattr(s,'OUTPUT',tmp_path);synthetic();collisions()
    assert s.read(tmp_path/'synthetic_integration/complete.json')['passed']
    assert s.read(tmp_path/'synthetic_pooling/validation.json')['equal_mass_brier_lower_bound']==.25
    assert supports(228).shape==(26106,2)


def test_adapter_parity_uses_original_helper_not_native_architecture_constructor():
    import pandas as pd
    from semantic_retraining.hybrid_improvements_application import scorer_parity
    from semantic_retraining.hybrid_improvements_readouts import QueryAdapter
    from semantic_retraining.unified_expansion import previous
    from iscci_validation.modeling import initialize_model
    matrix=np.array([[1,0],[1,1],[0,1],[1,1]],float);e=torch.rand(5,64);e[-1]=0
    m=initialize_model(2,e,1);a=QueryAdapter(m,matrix,['x','y'],['x','y'])
    data=pd.DataFrame({'Premise 1':['a','b'],'Premise 2':[np.nan,'c'],'Premise 3':[np.nan,np.nan],'Conclusion':['c','d']})
    assert scorer_parity(a,{'induction':data},list('abcd'),previous.previous.UPSTREAM).passed.all()


def test_publish_refuses_incomplete_science_before_git_or_network(tmp_path,monkeypatch):
    import json
    from semantic_retraining import hybrid_improvements_study as s,hybrid_improvements_publication as publication
    monkeypatch.setattr(s,'OUTPUT',tmp_path);(tmp_path/'complete.json').write_text(json.dumps({'complete':False}))
    def forbidden(*args,**kwargs):raise AssertionError('No Git/network before completion')
    monkeypatch.setattr(publication.subprocess,'run',forbidden)
    with pytest.raises(ValueError):publication.publish(push=True)


def test_exact_fixed_smoothing_reuses_previous_semantic_informed_definition():
    from semantic_retraining.hybrid_improvements_readouts import IntegrationAdapter
    from semantic_retraining.foundations_completion_math import SemanticInformedAdapter
    from semantic_retraining.foundations_math import semantic_kernel
    from semantic_retraining.experience_math import Experience
    x=np.array([[1,0],[1,1],[0,1],[1,1]],float);z=np.random.default_rng(3).normal(size=(4,64))
    a=IntegrationAdapter(x,semantic_kernel(z,10),rule='fixed');b=SemanticInformedAdapter(Experience(x),z,.5)
    s=torch.tensor([[0,4],[1,3]]);q=torch.tensor([[1,2,4],[0,2,4]])
    assert torch.allclose(a.get_ft_output(q,a.get_context_rep(s)),b.get_ft_output(q,b.get_context_rep(s)),atol=1e-6)
    missing=IntegrationAdapter(x,semantic_kernel(z,10),rule='adaptive',parameters=np.ones(4)*.5)
    assert torch.isnan(missing.get_ft_output(torch.tensor([[0,1]]),torch.tensor([[0,1,2]]))).all()


def test_movable_completion_characterization_excludes_fixed_source_assignments():
    from semantic_retraining.hybrid_improvements_environments import initial_swappable
    x=np.array([[1,0],[0,1]],bool);base=np.zeros_like(x);pool=np.ones_like(x)
    movable=initial_swappable(x,base,pool,np.ones(2,int),np.zeros(2,int),np.zeros(2,int))
    assert np.array_equal(movable,x)
    assert not initial_swappable(x,x,pool,np.ones(2,int),np.zeros(2,int),np.zeros(2,int)).any()


def test_mask_only_padding_probe_preserves_pairs_queries_and_stored_padding():
    from semantic_retraining.hybrid_improvements_pooling import PaddingRescaleProbe
    from iscci_validation.modeling import initialize_model
    e=torch.rand(5,64);e[-1]=0;m=initialize_model(3,e,0);probe=PaddingRescaleProbe(m)
    pair=torch.tensor([[0,1],[2,3]]);q=torch.tensor([[1,2],[0,3]])
    assert torch.equal(probe.get_context_rep(pair),m.get_context_rep(pair))
    assert torch.equal(probe.get_ft_output(q,probe.get_context_rep(pair)),m.get_ft_output(q,m.get_context_rep(pair)))
    assert torch.equal(m.input_to_independent.weight,e)
    singleton=torch.tensor([[0,4]])
    assert torch.equal(probe.get_context_rep(singleton),m.nonlinearity(m.independent_to_context(e[[0]])))


def test_entry_point_works_without_pythonpath(tmp_path):
    import os,subprocess,sys
    from pathlib import Path
    script=Path(__file__).resolve().parents[1]/'run_hybrid_improvements.py'
    env=dict(os.environ);env.pop('PYTHONPATH',None);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    r=subprocess.run([sys.executable,str(script),'--help'],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=60)
    assert r.returncode==0,r.stderr
    assert '--stage' in r.stdout
