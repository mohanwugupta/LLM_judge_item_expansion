"""Prior manipulations change only context selection, not native episode arrays."""
import numpy as np
import pandas as pd
import pytest
from semantic_retraining.environment_interactions_sampling import (
    ContextPriorDataset, concentrated_prior, policy_priors, posterior_batch,
    prior_reweight, sample_episodes, experience_statistics,
)
from semantic_retraining.experience_math import Experience
from semantic_retraining.rare_feature_sensitivity import RareFeatureDataset


def matrix():
    return pd.DataFrame([[1,1,0],[1,1,0],[1,0,1],[1,0,1],[0,0,1]],columns=list('abc'))


def test_prior_concentration_and_shuffles_preserve_strict_positive_weights():
    p=concentrated_prior(np.array([1.,2.,8.,10.]),.8)
    assert np.all(p>0) and p.sum()==pytest.approx(1)
    assert 1/np.sum(p*p)==pytest.approx(3.2,abs=1e-8)
    policies=policy_priors(matrix().values,np.array(['a','a','b','b','c']))
    for name,entry in policies.items():
        assert np.all(entry['prior']>0)
        if 'parent' in entry:
            np.testing.assert_array_equal(np.sort(entry['prior']),np.sort(policies[entry['parent']]['prior']))


def test_policy_metadata_is_json_serializable_without_numpy_scalars():
    import json
    policies=policy_priors(matrix().values,np.array(['a','a','b','b','c']))
    json.dumps({k:{a:b for a,b in v.items() if a!='prior'} for k,v in policies.items()})


def test_alternative_exact_posterior_matches_original_Experience():
    x=matrix().values;p=np.array([.1,.3,.6]);s=np.array([[0,5],[2,3]])
    actual=posterior_batch(x,s,p)
    for i,support in enumerate(s):np.testing.assert_allclose(actual[i],Experience(x,p).infer(support)['posterior'])
    with pytest.raises(ValueError):posterior_batch(x,s,np.array([1.,0.,0.]))


def test_uniform_native_episode_arrays_and_rng_are_exact():
    x=matrix();a=RareFeatureDataset(x,n_sequences=8,n_shot=(1,2));b=ContextPriorDataset(x,np.ones(3)/3,n_sequences=8,n_shot=(1,2))
    np.random.seed(33);expected=[a[i] for i in range(8)];after=np.random.get_state()
    np.random.seed(33);actual=[b[i] for i in range(8)];state=np.random.get_state()
    for aa,bb in zip(expected,actual):
        for key in aa:np.testing.assert_array_equal(aa[key],bb[key])
    np.testing.assert_array_equal(after[1],state[1])


def test_monte_carlo_actual_sampler_matches_prior_and_analytic_role_exposures():
    x=matrix().values;p=np.array([.65,.25,.1]);s,f,y=sample_episodes(x,p,16000,99)
    assert np.max(abs(np.bincount(f,minlength=3)/len(f)-p))<.015
    inclusion=np.array([(s==i).any(1).mean() for i in range(len(x))])
    np.testing.assert_allclose(inclusion,Experience(x,p).moments()['support_inclusion'],atol=.02)
    assert np.isnan(y[np.arange(len(s)),s[:,0]]).all()


def test_frozen_posterior_reweighting_and_statistics():
    p=np.array([[.1,.2,.7],[.3,.4,.3]])
    q=prior_reweight(p,np.ones(3)/3,np.array([.1,.3,.6]))
    expect=p*np.array([.1,.3,.6]);expect/=expect.sum(1,keepdims=True)
    np.testing.assert_allclose(q,expect)
    d=experience_statistics(matrix().values,np.ones(3)/3,1024)
    assert d['expected_exposure'].sum()==pytest.approx(1024)
    assert d['effective_contexts']==pytest.approx(3)


def test_nonuniform_training_resume_and_uniform_prefix_parity(tmp_path):
    import torch
    from functools import partial
    from unittest.mock import patch
    from semantic_retraining import capacity_exposure as native
    x=matrix();embedding=torch.randn(6,64);embedding[-1]=0
    with patch.object(native,'RareFeatureDataset',partial(ContextPriorDataset,prior=np.array([.2,.3,.5]))):
        complete,expected=native.fit(x,embedding,0,128,2,episodes=16,batch_size=8)
        native.fit(x,embedding,0,128,1,episodes=16,batch_size=8,directory=tmp_path,milestones=(1,))
        resumed,actual=native.fit(x,embedding,0,128,2,episodes=16,batch_size=8,resume=tmp_path/'epoch_0001/training_state.pt')
    pd.testing.assert_frame_equal(actual,expected)
    assert all(torch.equal(value,resumed.state_dict()[key]) for key,value in complete.state_dict().items())
    assert torch.equal(resumed.input_to_independent.weight,embedding)
    reference,_=native.fit(x,embedding,0,128,1,episodes=16,batch_size=8)
    with patch.object(native,'RareFeatureDataset',partial(ContextPriorDataset,prior=np.ones(3)/3)):
        uniform,_=native.fit(x,embedding,0,128,1,episodes=16,batch_size=8)
    assert all(torch.equal(value,uniform.state_dict()[key]) for key,value in reference.state_dict().items())


def test_resume_state_is_bound_to_the_context_prior_and_seed(tmp_path):
    import torch
    from semantic_retraining import environment_interactions_sampling as a
    state=tmp_path/'training_state.pt';torch.save({'epoch':2,'signature':{'seed':0}},state)
    job={'id':'policy_a','seed':0,'prior_sha256':'prior_a'}
    with pytest.raises(ValueError,match='Unattested'):a.verify_prior_binding(job,state)
    a.write_prior_binding(job,state);a.verify_prior_binding(job,state)
    with pytest.raises(ValueError,match='prior|binding'):a.verify_prior_binding(dict(job,prior_sha256='prior_b'),state)
    with pytest.raises(ValueError,match='prior|binding'):a.verify_prior_binding(dict(job,seed=1),state)
    state.write_bytes(b'different model state')
    with pytest.raises(ValueError,match='binding'):a.verify_prior_binding(job,state)


def test_prefix_attestation_checks_optimizer_rng_and_sampling_counts(tmp_path,monkeypatch):
    import torch
    from functools import partial
    from unittest.mock import patch
    from leuven_expansion import stage1_collection as io
    from semantic_retraining import environment_interactions_sampling as a,capacity_exposure as native
    monkeypatch.setattr(a.study,'OUTPUT',tmp_path)
    x=matrix();embedding=torch.randn(6,64);embedding[-1]=0;p=np.array([.2,.3,.5])
    job={'id':'measured','seed':0,'prior_sha256':'same_prior'}
    io.atomic_json(tmp_path/'A/prefix_profile.json',{'profiles':[{'id':'measured'}]})
    with patch.object(native,'RareFeatureDataset',partial(ContextPriorDataset,prior=p)):
        native.fit(x,embedding,0,128,2,directory=tmp_path/'original',milestones=(2,))
        original=torch.load(tmp_path/'original/epoch_0002/training_state.pt',weights_only=False)
        corrupted=tmp_path/'unattested/epoch_0002/training_state.pt';corrupted.parent.mkdir(parents=True)
        original['rng']['torch'][0]^=1;torch.save(original,corrupted)
        with pytest.raises(ValueError,match='state|RNG|prior'):a.attest_initial_prefix(job,x,embedding,corrupted)


def test_binding_records_native_epoch_and_signature(tmp_path):
    import torch
    from semantic_retraining import environment_interactions_sampling as a
    path=tmp_path/'training_state.pt';torch.save({'epoch':2,'signature':{'seed':0,'batch_size':128}},path)
    a.write_prior_binding({'id':'a','seed':0,'prior_sha256':'p'},path)
    record=a.study.read(tmp_path/'sampling_binding.json')
    assert record['epoch']==2 and record['native_signature']=={'seed':0,'batch_size':128}


def test_resume_epoch_must_match_its_milestone_and_not_exceed_target(tmp_path):
    import torch
    from semantic_retraining import environment_interactions_sampling as a
    path=tmp_path/'epoch_0400/training_state.pt';path.parent.mkdir()
    torch.save({'epoch':1600,'signature':{'seed':0}},path)
    with pytest.raises(ValueError,match='epoch'):a.write_prior_binding({'id':'a','seed':0,'prior_sha256':'p'},path)
