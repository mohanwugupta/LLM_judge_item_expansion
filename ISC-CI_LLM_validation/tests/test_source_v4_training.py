import numpy as np
import pandas as pd
import pytest

from semantic_retraining.source_v4 import registry, validate_matrix, paired_differences


def test_registry_preserves_both_frozen_thresholds_and_four_seed_plan():
    conditions=registry()
    assert len(conditions)==6
    assert {r['variant'] for r in conditions.values()}=={'locked','calibrated'}
    assert all(r['generation'] in ['v3_1_A','v3_1_B','v3_1_C'] for r in conditions.values())
    assert len(conditions)*4==24


def test_matrix_validation_rejects_missing_labels_objects_or_nonbinary_values():
    x=pd.DataFrame({'f':[1,0],'g':[0,1]},index=['o1','o2'])
    before=x.copy(deep=True)
    validate_matrix(x,{'f':6,'g':32},['o1','o2'])
    pd.testing.assert_frame_equal(x,before)
    for labels,ids in [({'f':6},['o1','o2']),({'f':6,'g':33},['o1','o2']),({'f':6,'g':32},['o2','o1'])]:
        with pytest.raises(ValueError):validate_matrix(x,labels,ids)
    with pytest.raises(ValueError):validate_matrix(x*.5,{'f':6,'g':32},['o1','o2'])


def test_pruning_can_never_add_non_source_positives():
    source=pd.DataFrame({'f':[1,0],'g':[0,1]},index=['o1','o2'])
    judged=source.copy();judged.iloc[1,0]=1
    with pytest.raises(ValueError,match='non-source'):
        validate_matrix(judged,{'f':6,'g':32},['o1','o2'],source)


def test_paired_comparison_preserves_seed_item_alignment():
    rows=[]
    for group,correct in [('v4',[1,0,1]),('source',[0,0,1])]:
        for seed in range(4):
            for item,value in enumerate(correct):
                rows.append(dict(group='hub:'+group,variant=0,seed=seed,item=str(item),correct=value))
    a=pd.DataFrame(rows)
    result=paired_differences(a,[('v4','source')],repetitions=100)
    assert result.iloc[0]['mean']==pytest.approx(1/3)
    with pytest.raises(ValueError):paired_differences(a.iloc[:-1],[('v4','source')],100)


def test_preservation_checks_allow_resolved_external_source_paths(tmp_path):
    from semantic_retraining.source_v4 import _verify
    from leuven_expansion import stage1_collection as io
    path=tmp_path/'source.csv';path.write_text('preserved')
    hashes={str(path):io.sha(path)}
    _verify(hashes)
    path.write_text('changed')
    with pytest.raises(ValueError):_verify(hashes)


def test_diagnostics_batches_both_native_input_tensors_not_the_input_list():
    import torch
    from semantic_retraining.source_v4 import fit_diagnostics
    x=[torch.ones((70,2)),torch.ones((70,3))]
    target=torch.zeros((70,5));target[:,0]=1;target[:,4]=1
    batches=[]
    class Model:
        def __call__(self,inputs,take_sigmoid=False):
            assert len(inputs)==2 and inputs[0].shape[0]==inputs[1].shape[0]
            batches.append(inputs[0].shape[0])
            return torch.ones((inputs[0].shape[0],5))
    result=fit_diagnostics(Model(),list(range(70)),x,target,2)
    assert batches==[64,6]
    expected=torch.nn.functional.binary_cross_entropy_with_logits(torch.ones_like(target),target)
    assert result['final_bce']==pytest.approx(float(expected),abs=1e-7)
    assert result['semantic_positive_recall']==result['auxiliary_positive_recall']==1


def test_diagnostics_match_native_full_batch_loss_and_preserve_weights():
    import torch
    from leuven_expansion import luna_automated_training as native
    from semantic_retraining.source_v4 import fit_diagnostics
    models=native.original_models();torch.manual_seed(17)
    model=models.ISCModel(num_objects=350,num_output=5,num_tasks=36,
        num_hub_hidden_units=64,num_task_context_units=16,num_context_dependent_hidden_units=128,
        biases=True,lr=.05,device='cpu')
    x=[torch.eye(350)[:70],torch.eye(36)[torch.arange(70)%36]]
    y=torch.randint(0,2,(70,5)).float()
    before={k:v.clone() for k,v in model.state_dict().items()}
    with torch.no_grad():expected=float(model.loss_fn(model(x,take_sigmoid=False),y))
    result=fit_diagnostics(model,list(range(70)),x,y,2)
    assert result['final_bce']==pytest.approx(expected,abs=1e-7)
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
