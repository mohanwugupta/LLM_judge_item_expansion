from pathlib import Path
import pytest
from semantic_retraining import environment_interactions_pipeline as pipeline
from semantic_retraining import environment_interactions_study as study


def test_failed_workstream_does_not_claim_complete_or_raise_into_unrelated_work(monkeypatch,tmp_path):
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(study,'verify',lambda:None);monkeypatch.setattr(study,'budget',lambda:{})
    class Broken:
        @staticmethod
        def run(allow_training=False):raise ValueError('demonstrated failure')
    monkeypatch.setattr(pipeline,'module',lambda _:Broken)
    assert not pipeline.workstream('A',True)
    record=study.read(tmp_path/'workstreams/A/status.json')
    assert record['complete'] is False and 'demonstrated failure' in record['error']


def test_completion_requires_all_workstreams_not_only_trained_models(monkeypatch,tmp_path):
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    with pytest.raises(ValueError,match='workstream'):pipeline.require_workstreams()


def test_no_duplicate_fit_manifest_entries():
    with pytest.raises(ValueError,match='Duplicate'):pipeline.deduplicate([dict(id='a',workstream='A'),dict(id='a',workstream='A')])
    assert len(pipeline.deduplicate([dict(id='a',workstream='A'),dict(id='a',workstream='B')]))==2


def test_pending_native_fit_cannot_be_marked_completed(monkeypatch,tmp_path):
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(study,'verify',lambda:None);monkeypatch.setattr(study,'budget',lambda:{})
    class Incomplete:
        @staticmethod
        def run(allow_training=False):return {'pending_jobs':1}
    monkeypatch.setattr(pipeline,'module',lambda _:Incomplete)
    assert not pipeline.workstream('C',True)
    assert not study.read(tmp_path/'workstreams/C/status.json')['complete']


def test_publication_refuses_partial_results(monkeypatch,tmp_path):
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    with pytest.raises(ValueError,match='completion'):pipeline.publish(False)


def test_profile_reuses_measured_prefix_timing_not_a_zero_update_resume(monkeypatch,tmp_path):
    from leuven_expansion import stage1_collection as io
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(study,'verify',lambda:None)
    monkeypatch.setattr(study,'budget',lambda:{'peak_rss_bytes':1000})
    io.atomic_json(tmp_path/'preflight.json',{'passed':True})
    measured=[{'id':'human','epochs':2,'seconds':4.},{'id':'v6','epochs':2,'seconds':3.}]
    io.atomic_json(tmp_path/'A/prefix_profile.json',{'profiles':measured})
    monkeypatch.setattr(pipeline,'prepare',lambda:{'jobs':[],'resource_forecast':{'new_native_ci':10,'conservative_native_training_hours':2}})
    class Sampling:
        @staticmethod
        def fit(*a,**kw):pytest.fail('Already profiled prefixes must not be retimed with no updates')
    monkeypatch.setattr(pipeline,'module',lambda _:Sampling)
    assert pipeline.profile()['profiles']==measured


def test_completed_run_verifies_and_never_reexecutes_workstreams(monkeypatch,tmp_path):
    from leuven_expansion import stage1_collection as io
    report=tmp_path/'reports';report.mkdir()
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(study,'REPORT',report)
    calls=[];monkeypatch.setattr(study,'verify',lambda:calls.append('verify'))
    io.atomic_json(tmp_path/'complete.json',{'complete':True})
    io.atomic_json(report/'reproducibility_manifest.json',{'report_hashes':{},'source_hashes':{},'code_hashes':{}})
    monkeypatch.setattr(pipeline,'preflight',lambda:pytest.fail('Completed science must not rerun preflight/analyses'))
    pipeline.run()
    assert calls==['verify']
    assert study.read(tmp_path/'status.json')['complete']


def test_requested_publication_occurs_only_after_completed_manifest_verification(monkeypatch,tmp_path):
    from leuven_expansion import stage1_collection as io
    report=tmp_path/'reports';report.mkdir()
    monkeypatch.setattr(study,'OUTPUT',tmp_path);monkeypatch.setattr(study,'REPORT',report)
    calls=[];monkeypatch.setattr(study,'verify',lambda:calls.append('verify'))
    monkeypatch.setattr(pipeline,'publish',lambda push=False:calls.append(('publish',push)))
    io.atomic_json(tmp_path/'complete.json',{'complete':True})
    io.atomic_json(report/'reproducibility_manifest.json',{'report_hashes':{},'source_hashes':{},'code_hashes':{}})
    pipeline.run(publish_when_complete=True)
    assert calls==['verify',('publish',True)]


def test_preflight_rejects_sources_changed_while_tests_run(monkeypatch,tmp_path):
    from types import SimpleNamespace
    source=tmp_path/'source.py';source.write_text('original')
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    monkeypatch.setattr(pipeline,'validation_sources',lambda:[source])
    def mutate(*args,**kwargs):
        source.write_text('changed');return SimpleNamespace(returncode=0,stdout='passed',stderr='')
    monkeypatch.setattr(pipeline.subprocess,'run',mutate)
    with pytest.raises(ValueError,match='Preflight'):pipeline.preflight()
    record=study.read(tmp_path/'preflight.json')
    assert not record['passed'] and record['source_changes']==[str(source)]


def test_status_counts_new_fits_separately_from_reuse_and_decoder_jobs(monkeypatch,tmp_path,capsys):
    import json
    from leuven_expansion import stage1_collection as io
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    done=tmp_path/'done';done.mkdir();io.atomic_json(done/'complete.json',{'files':{}})
    jobs=[{'id':'a','workstream':'A','kind':'CI','directory':str(done)},
          {'id':'b','workstream':'A','kind':'CI','directory':str(tmp_path/'pending')},
          {'id':'reference','workstream':'A','kind':'CI','reuse':True,'directory':str(tmp_path/'reference')},
          {'id':'decoder','workstream':'B','kind':'heldout_decode','new_native_fits':0,'directory':str(tmp_path/'decoder')}]
    io.atomic_json(tmp_path/'missing_fit_manifest.json',{'jobs':jobs,'readout_jobs':[]})
    pipeline.status();result=json.loads(capsys.readouterr().out)
    assert result['progress']['A']['new_native_complete']==1
    assert result['progress']['A']['new_native_total']==2
    assert result['progress']['A']['reused_native_total']==1
    assert result['progress']['B']['new_native_total']==0


def test_conditional_cross_cannot_be_silently_left_pending(monkeypatch):
    from semantic_retraining import environment_interactions_sampling_cross as cross
    monkeypatch.setattr(cross,'run',lambda allow_training=False:{'status':'triggered_pending_fits'})
    with pytest.raises(ValueError,match='Conditional'):pipeline.conditional_extensions()
    monkeypatch.setattr(cross,'run',lambda allow_training=False:{'status':'not_triggered'})
    assert pipeline.conditional_extensions()['status']=='not_triggered'


def test_completed_workstream_is_verified_but_never_reexecuted(monkeypatch,tmp_path):
    from leuven_expansion import stage1_collection as io
    monkeypatch.setattr(study,'OUTPUT',tmp_path)
    monkeypatch.setattr(study,'verify',lambda:None)
    monkeypatch.setattr(study,'budget',lambda:{})
    folder=tmp_path/'workstreams/A';folder.mkdir(parents=True)
    io.atomic_json(folder/'status.json',dict(stage='complete',complete=True))
    study.finish(folder)
    before=io.sha(folder/'complete.json')
    monkeypatch.setattr(pipeline,'module',lambda _:pytest.fail('Completed analysis must not be rewritten'))
    assert pipeline.workstream('A',True)
    assert io.sha(folder/'complete.json')==before
