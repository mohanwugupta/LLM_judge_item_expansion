from pathlib import Path
import numpy as np
import pandas as pd


def test_frozen_forecast_precedes_scoring_and_saves_real_loss_fields(tmp_path,monkeypatch):
    from semantic_retraining import functional_inference as w
    from semantic_retraining.mechanistic_readouts import fit_application
    from semantic_retraining.hybrid_improvements_readouts import episodes,exact_probabilities
    from leuven_expansion.stage1_collection import atomic_json
    x=(np.random.default_rng(8).random((12,6))<.6).astype(float)
    x[:4]=1
    matrix=tmp_path/'matrix.csv'; pd.DataFrame(x).to_csv(matrix)
    z=.8*x+.1; membership=tmp_path/'membership.npz'; np.savez_compressed(membership,oof=z)
    bank={}
    for phase,n in [('train',40),('validation',20),('test',12)]:
        support,generating,labels=episodes(x,n,{'train':3,'validation':4,'test':5}[phase])
        exact=exact_probabilities(x,support); p=.8*exact+.2/x.shape[1]
        bank.update({phase+'_support':support,phase+'_generating':generating,phase+'_labels':labels,
            phase+'_cp':p,phase+'_exact':exact,phase+'_entropy':-np.sum(p*np.log(p),1)/np.log(x.shape[1])})
    bank['test_truth']=bank['test_exact']@x.T; bank['test_native']=bank['test_cp']@x.T
    bankpath=tmp_path/'bank.npz'; np.savez_compressed(bankpath,**bank)
    ref=dict(id='toy',matrix=str(matrix),checkpoint=str(tmp_path/'unused.pt'))
    env=dict(query_train=list(range(8)),query_test=list(range(8,12)))
    monkeypatch.setattr(w,'reference',lambda *a:ref); monkeypatch.setattr(w,'environment',lambda *a:env)
    monkeypatch.setattr(w,'bank',lambda *a:bankpath); monkeypatch.setattr(w.study,'budget',lambda *a:None)
    monkeypatch.setattr(w.study,'config',lambda:dict(bootstrap_draws=40))
    fitdir=tmp_path/'readout'
    y=w.noise.mask_queries(bank['train_labels'],env['query_train']); vy=w.noise.mask_queries(bank['validation_labels'],env['query_train'])
    fit_application(bank['train_cp'],z,y,bank['validation_cp'],vy,fitdir,passes=80,maximum_passes=80)
    job=dict(id='toy',environment='toy',seed=0,kind='actual',family='R0',condition='R0',draw=0,
        membership=str(membership),fit_directory=str(fitdir),directory=str(tmp_path/'case'),reuse=True)
    w.freeze_predictions(job)
    source=Path(job['directory'])/'prospective/predictions.csv.gz'; before=source.read_bytes()
    w.evaluate(job)
    assert source.read_bytes()==before
    loss=pd.read_csv(Path(job['directory'])/'evaluation/episode_metrics.csv.gz')
    assert {'excess_brier','brier','log_loss'}<=set(loss)
    assert set(loss.mechanism)>={'M0_native','M1_direct','M3_learned','M4_corrected','M_exact'}
    assert (Path(job['directory'])/'evaluation/complete.json').exists()


def test_controller_job_retains_packed_item_predictions_and_unconditional_control(tmp_path,monkeypatch):
    from semantic_retraining import functional_control as c
    from leuven_expansion.stage1_collection import atomic_json
    h=np.random.default_rng(3).normal(size=(10,4)).astype(np.float32)
    x=np.tile([[1,0,1,0]],(10,1)); tasks=np.array([0,0,1,1]); pairs=np.array([(o,t) for o in range(10) for t in range(2)])
    inputs=tmp_path/'inputs'; inputs.mkdir()
    np.savez_compressed(inputs/'targets.npz',values=x,tasks=tasks,pairs=pairs)
    atomic_json(inputs/'splits.json',[dict(train=list(range(16)),test=list(range(16,20)))])
    monkeypatch.setattr(c,'representation',lambda *a:(h,None,None,dict(path='toy',sha256='frozen')))
    monkeypatch.setattr(c,'prepare',lambda:dict(inputs={'toy':dict(directory=str(inputs))}))
    monkeypatch.setattr(c.study,'require_training_gate',lambda:None); monkeypatch.setattr(c.study,'budget',lambda *a:None)
    monkeypatch.setattr(c.study,'OUTPUT',tmp_path/'output')
    job=dict(id='toy',environment='toy',condition='R0',seed=0,draw=0,family='direct',directory=str(tmp_path/'fit'))
    c.fit_job(job)
    with np.load(Path(job['directory'])/'predictions.npz') as z:
        assert len(z['offsets'])==len(pairs)+1 and len(z['probability'])==40
    assert (Path(job['directory'])/'unconditional_item_metrics.csv.gz').exists()
    assert (Path(job['directory'])/'complete.json').exists()
