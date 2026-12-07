import numpy as np
import pandas as pd
import pytest

from semantic_retraining import full_domain40 as pipeline


def test_current_schedule_and_matched_only_jobs():
    cfg=pipeline.config()
    assert cfg['stage1_epochs']==40 and cfg['seeds']==[0,1,2,3]
    jobs=pipeline.jobs()
    assert len(jobs)==52 and len({a for a,b,s in jobs})==13
    assert all(a==b for a,b,s in jobs)
    with pytest.raises(ValueError):pipeline.check_pair('v3_A','human',0)


def test_production_paths_pass_existing_preservation_guard():
    from semantic_retraining.provenance import validate_output_directory
    for p in pipeline.locations():validate_output_directory(p/'models/human/seed_0')


def test_current_entrypoint_uses_full_domain40(monkeypatch):
    import run_semantic_retraining
    calls=[];monkeypatch.setattr(pipeline,'main',lambda args:calls.extend(args) or 0)
    assert run_semantic_retraining.main(['--stage','plan'])==0
    assert calls==['--stage','plan']


def test_current_cli_imports_project_in_fresh_process():
    import subprocess,sys,json
    result=subprocess.run([sys.executable,str(pipeline.ROOT/'run_semantic_retraining.py'),'--stage','plan'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['stage1_epochs']==40


def test_fresh_stage1_uses_native_trainer_at40(monkeypatch):
    import isc_training
    calls=[]
    monkeypatch.setattr(isc_training,'fit',lambda x,y,seed,epochs:calls.append((seed,epochs)))
    pipeline.fit_stage1(None,None,2)
    assert calls==[(2,40)]


def test_release_projection_is_exact_provenance_not_nearest_semantic_guess():
    x=np.arange(4*64,dtype=np.float32).reshape(4,64)
    released=x[[2,0,2]]
    idx,errors=pipeline.release_indices(released,x)
    assert idx.tolist()==[2,0,2] and (errors==0).all()
    with pytest.raises(ValueError):pipeline.release_indices(released+.01,x)
    with pytest.raises(ValueError):pipeline.release_indices(released,np.vstack([x,x[2]]))


def test_context_filter_preserves_projection_and_empty_objects_without_invention():
    source=pd.DataFrame({'shared':[1,1,1,1,0],'rare':[1,0,0,0,0]},index=list('abcde'))
    result=pipeline.context_matrix(source,np.arange(5),list('ABCDE'))
    assert list(result.index)==list('ABCDE') and list(result)==['shared']
    assert result.loc['E'].sum()==0 and result.values.sum()==4
    pd.testing.assert_frame_equal(source,pd.DataFrame({'shared':[1,1,1,1,0],'rare':[1,0,0,0,0]},index=list('abcde')))


def test_projection_never_normalizes_or_changes_padding():
    import torch
    from semantic_retraining.transfer_embeddings import frozen_embedding
    values=np.arange(3*64,dtype=np.float32).reshape(3,64)/200
    projected=values[[1,0,1]]
    embedding=frozen_embedding(projected,['a','b','c'],['a','b','c'])
    assert torch.equal(embedding[:-1],torch.from_numpy(projected))
    assert torch.equal(embedding[-1],torch.zeros(64))


def test_native_ci_smoke_preserves_frozen_transferred_activations(tmp_path):
    from semantic_retraining.transfer_embeddings import train_context,load_context,frozen_embedding
    matrix=pd.DataFrame({'a':[1,1,1,1,0,0],'b':[0,0,1,1,1,1]},index=list('ABCDEF'))
    values=np.random.default_rng(4).random((6,64),dtype=np.float32)
    result=train_context(matrix,values,list(matrix.index),'fixture','fixture',0,tmp_path,{'test_only':True},diagnostic=True)
    assert result['status']=='diagnostic_complete' and result['complete'] is False
    model,_,_=load_context(tmp_path,matrix,frozen_embedding(values,list(matrix.index),list(matrix.index)))
    assert not model.input_to_independent.weight.requires_grad


def test_report_renders_all_matched_labels_without_reanalysis(tmp_path,monkeypatch):
    import sys
    sys.path.append(str(pipeline.ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    monkeypatch.setenv('MPLCONFIGDIR','/private/tmp/iscci-compression-mpl')
    monkeypatch.setattr(pipeline,'locations',lambda:(tmp_path,tmp_path))
    pd.DataFrame([dict(condition=c,context_features=10,empty_objects=0,
        luna_features_before_stage2_filter=100,luna_retained_fraction=.1)
        for c in pipeline.conditions()]).to_csv(tmp_path/'coverage.csv',index=False)
    order=['released','original_reconstructed',*pipeline.conditions()]
    (tmp_path/'statistics').mkdir()
    pd.DataFrame([dict(condition=c,task=t,dataset=t,metric=m,mean=.6,ci_low=.5,ci_high=.7)
        for c in order for t in ['nonmonotonicity','thematic','induction','similarity','asymmetry','context']
        for m in ['paper_statistic','model_argument2_rate']]).to_csv(tmp_path/'statistics/summary.csv',index=False)
    pd.DataFrame([dict(condition=c,seed=0,input_object_rdm_spearman=.3,semantic_to_released_rdm_spearman=.4)
        for c in pipeline.conditions()]).to_csv(tmp_path/'input_and_semantic_geometry.csv',index=False)
    pd.DataFrame([dict(condition=c,reference='released',seed=0,context_rdm_spearman=.5,membership_logit_spearman=.6)
        for c in pipeline.conditions()]).to_csv(tmp_path/'representation_comparisons.csv',index=False)
    pipeline._report(tmp_path)
    assert (tmp_path/'argument_preferences.png').stat().st_size>10000
    assert 'Stricter threshold (>=1)' in (tmp_path/'RESULTS.md').read_text()
    assert 'at least four object rows' in (tmp_path/'RESULTS.md').read_text()
    assert 'Why This Must Be Revisited' in (tmp_path/'RESULTS.md').read_text()
