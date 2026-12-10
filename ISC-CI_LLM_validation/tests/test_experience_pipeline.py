import numpy as np
import pandas as pd
import pytest
from semantic_retraining.experience_pipeline import inventory_key, compare_sampler
from semantic_retraining.experience_evaluation import paired_mechanisms, weighted_statistics


def test_inventory_identity_includes_context_labels_and_object_order():
    a=pd.DataFrame([[1,0],[1,1]],index=['a','b'],columns=['x','y'])
    assert inventory_key(a)==inventory_key(a.copy())
    assert inventory_key(a)!=inventory_key(a.rename(columns={'x':'z'}))
    assert inventory_key(a)!=inventory_key(a.iloc[::-1])


def test_actual_sampler_monte_carlo_agrees_including_padding():
    result=compare_sampler(np.array([[1,1,1],[0,1,1],[0,0,1],[0,0,0]]),10000,47)
    assert result['passed']
    assert result['query_length_always_N']
    assert result['support_padding_targets_zero']


def test_paired_bootstrap_does_not_create_bayesian_seeds():
    def frame(condition,seed,p):
        return pd.DataFrame(dict(condition=condition,seed=seed,task='similarity',dataset='test',
            item_id=list('abcd'),cluster_id=list('abcd'),human=[0.,.3,.7,1.],prediction=p,
            paper_selected=True,cv_prediction=p))
    neural=pd.concat([frame('a',s,[0,.2,.6,1]) for s in range(4)])
    det=frame('a',0,[0,.3,.7,1.])
    result=paired_mechanisms(det,neural,'a','a',draws=30,seed=19)
    assert set(result.deterministic_environments)=={1}
    assert set(result.neural_seeds)=={4}
    assert result.iloc[0]['difference_exact_minus_neural']>0


def test_vectorized_bootstrap_matches_original_measure_with_repeated_items():
    from iscci_validation.behavior import metrics_for_items
    f=pd.DataFrame(dict(task=['similarity']*4,human=[.1,.4,.3,.9],prediction=[.3,.1,.6,.8],paper_selected=True))
    counts=np.array([[2,0,1,1],[0,1,2,3]])
    actual=weighted_statistics(f,counts)
    for i,row in enumerate(counts):
        expanded=f.iloc[np.repeat(np.arange(4),row)]
        assert actual['paper_statistic'][i]==pytest.approx(metrics_for_items(expanded)['paper_statistic'])


def test_original_static_module_loads_its_own_dependencies_and_reuses_contrast():
    from semantic_retraining.experience_evaluation import static_items,_original_module
    module=_original_module()
    assert 'IntegratedSemanticsControlContextInference' in module.__file__
    x=pd.DataFrame([[1,1,0],[1,0,1]],index=['a','b'])
    data=pd.DataFrame({'source_row':['0'],'Dataset':['test'],'Premise 1':['a'],
        'Premise 2':[np.nan],'Premise 3':[np.nan],'Conclusion':['b'],'Human':[.6]})
    assert static_items('induction',data,x,'tversky').prediction.iloc[0]==pytest.approx(0.)


def test_original_scm_receives_equivalent_float_inputs_for_native_inplace_division():
    from semantic_retraining.experience_evaluation import static_items
    x=pd.DataFrame([[1,1,0],[1,0,1],[1,0,0],[1,1,1]],index=['monkey','beaver','bison','dromedary'])
    data=pd.DataFrame({'source_row':['0'],'Dataset':['test'],'Premise 1':['monkey'],
        'Premise 2':[np.nan],'Premise 3':[np.nan],'Conclusion':['beaver'],'Human':[.6]})
    assert np.isfinite(static_items('induction',data,x,'scm').prediction.iloc[0])
