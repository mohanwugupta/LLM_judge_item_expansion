import numpy as np
import pytest
import torch
from semantic_retraining.foundations_completion_math import (subspace_overlap,prototype_scores,
    SemanticInformedAdapter,robust_candidates,stable_weighted_statistics)


def test_completion_correlations_center_nearly_constant_predictions():
    import pandas as pd
    h=np.arange(6.);f=pd.DataFrame(dict(human=h,prediction=10+h*1e-10,task='induction',paper_selected=True))
    result=stable_weighted_statistics(f,np.ones((1,6)))
    assert np.isclose(result['pearson_r'][0],1,atol=1e-6)
from semantic_retraining.experience_math import Experience,InferenceAdapter


def test_object_subspace_not_neuron_coordinate_alignment():
    rng=np.random.default_rng(2);a=rng.normal(size=(20,4));rotation=np.linalg.qr(rng.normal(size=(4,4)))[0]
    assert np.isclose(subspace_overlap(a,a@rotation),1.)
    assert subspace_overlap(a,rng.normal(size=(20,4)))<1


def test_semantic_adapter_native_limit_and_padding_and_undefined():
    x=np.array([[1,0],[1,1],[0,1],[0,1]]);e=Experience(x)
    a=InferenceAdapter(e,'actual');b=SemanticInformedAdapter(e,np.eye(4),weight=0)
    support=torch.tensor([[0,4]]);q=torch.tensor([[0,1,2,4]])
    assert torch.allclose(a.get_ft_output(q,a.get_context_rep(support)),b.get_ft_output(q,b.get_context_rep(support)))
    assert torch.isnan(b.get_ft_output(q,b.get_context_rep(torch.tensor([[0,2]])))) .all()


def test_prototype_validation_is_out_of_sample_and_reports_chance():
    prototypes=np.eye(3);held=np.repeat(np.eye(3),2,axis=0);labels=np.repeat(np.arange(3),2)
    r=prototype_scores(prototypes,held,labels)
    assert r['accuracy']==1 and r['chance']==1/3 and r['validated']
    with pytest.raises(ValueError):prototype_scores(prototypes,held,np.zeros(5))


def test_novel_predictions_require_all_draws_and_seeds_not_one_extreme():
    x=np.ones((3,4,5));y=-np.ones_like(x)
    assert robust_candidates(x,y).all()
    x[0,0,0]=np.nan;x[1,:,1]=-2
    r=robust_candidates(x,y)
    assert not r[0] and not r[1]


def test_mechanism_interaction_draws_share_reference_and_sampling():
    from semantic_retraining.foundations_completion_math import interaction_draws
    h=np.arange(8.);a=np.tile(h,(4,1));b=np.tile(a,(3,1,1));c=[a,b,b,b]
    x=interaction_draws(c,h,np.arange(8),100,4);y=interaction_draws(c,h,np.arange(8),100,4)
    assert np.array_equal(x,y) and np.allclose(x,0)


def test_saturation_diagnostic_clip_is_representable_at_one_e_minus_nine():
    from semantic_retraining.foundations_completion_math import NumericalHybrid
    class Network:
        def get_context_rep(self,s):return torch.zeros(len(s),2)
        def context_to_task_output(self,c):return torch.tensor([[-1000.,1000.]]).repeat(len(c),1)
    n=Network();a=NumericalHybrid(n,np.array([[0,1],[1,1]]),1e-9);p=a.get_ft_output(torch.tensor([[0,2]]),a.get_context_rep(torch.tensor([[0,2]])))
    assert torch.isfinite(p).all() and p.dtype==torch.float64


def test_matched_preprocessing_centers_coordinates_without_aligning_neurons():
    from semantic_retraining.foundations_preprocessing import standardized
    x=np.random.default_rng(4).normal(size=(50,64))*np.arange(1,65)+np.arange(64)
    z=standardized(x)
    assert np.max(abs(z.mean(0)))<1e-6
    assert np.isclose(np.mean(np.sum(z*z,axis=1)),64)


def test_automatic_publication_refuses_partial_study_before_any_git_calls(tmp_path,monkeypatch):
    import json
    from semantic_retraining import foundations_publish as publication
    (tmp_path/'complete.json').write_text(json.dumps(dict(complete=False)))
    monkeypatch.setattr(publication,'OUTPUT',tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('No git or network call permitted before the completion gate')
    monkeypatch.setattr(publication.subprocess,'run',forbidden)
    with pytest.raises(ValueError):publication.publish(push=True)


def test_undefined_seed_statistic_does_not_produce_spurious_bootstrap_p_value():
    import pandas as pd
    from semantic_retraining.foundations_completion_math import paired_difference
    rows=[];human=np.arange(6.)
    for condition in ['a','b']:
        for seed in range(4):
            prediction=np.ones(6) if condition=='a' and seed==0 else human
            rows.append(pd.DataFrame(dict(family=condition,draw=-1,seed=seed,item_id=list('abcdef'),cluster_id=list('abcdef'),task='induction',dataset='toy',human=human,prediction=prediction,paper_selected=True)))
    r=paired_difference(pd.concat(rows),'a','b',draws=100)
    assert np.isnan(r['difference']) and np.isnan(r['p_centered_bootstrap']) and r['status']=='undefined_seed_statistic'
