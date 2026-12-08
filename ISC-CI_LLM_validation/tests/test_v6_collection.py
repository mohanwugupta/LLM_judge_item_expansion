from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import numpy as np
import pytest

from v6_completion_collection import ScopedJournal, BudgetStop, SafetyStop, Caller, plan_units, resolve_unit
from leuven_expansion.hosted_support.journal import Journal


def test_scoped_budget_is_atomic_across_independent_journal_instances(tmp_path):
    path = tmp_path/'ledger.sqlite3'
    old = Journal(path, cap=100)
    old.reserve('historical', 20, {'old': True})
    a = ScopedJournal(path, cap=100, run_id='v6', run_cap=1)
    b = ScopedJournal(path, cap=100, run_id='v6', run_cap=1)
    def reserve(i):
        try:
            [a,b][i%2].reserve(str(i), .6, {'unit':str(i)})
            return True
        except BudgetStop:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(reserve,range(2))) == 1
    assert a.run_report()['accounted_usd'] == .6
    assert old.state('historical') == 'reserved'


def test_settlement_frees_only_its_own_unused_reservation_and_replay_is_free(tmp_path):
    path = tmp_path/'ledger.sqlite3'
    j = ScopedJournal(path,cap=100,run_id='v6',run_cap=1)
    j.reserve('a',.6,{'x':1}); assert j.mark_sent('a')
    j.finish('a',{'ok':True},cost=.1)
    j.reserve('a',.6,{'x':1})
    assert not j.mark_sent('a')
    j.reserve('b',.6,{'x':2})
    assert j.run_report()['accounted_usd'] == .7
    with pytest.raises(ValueError):j.reserve('a',.6,{'x':'different'})


def test_uncertain_charges_remain_reserved_and_cannot_authorize_third_attempt(tmp_path):
    j = ScopedJournal(tmp_path/'ledger.sqlite3',cap=100,run_id='v6',run_cap=1)
    j.reserve('a',.4,{'phase':'primary','attempt':0}); j.mark_sent('a')
    j.finish('a',{'error_class':'TimeoutError'},cost=None)
    j.abandon_network('a',attempt=0)
    assert j.state('a') == 'abandoned_reserved'
    assert j.run_report()['reserved_usd'] == .4
    with pytest.raises(ValueError):j.abandon_network('a',attempt=2)
    with pytest.raises(BudgetStop):j.reserve('b',.7,{'phase':'replacement'})


def test_units_cover_every_pair_once_and_round_robin_objects():
    x=np.array([[1,1,1],[1,0,1],[0,1,0]],dtype=bool)
    units=plan_units(x,2,7)
    pairs=[(u['object_index'],f) for u in units for f in u['feature_indices']]
    assert len(pairs)==len(set(pairs))==int(x.sum())
    assert len({u['object_index'] for u in units[:3]})==3


def test_only_uncertain_primary_triggers_adjudication_and_failure_is_missing():
    unit={'key':'unit','object_index':0,'feature_indices':[0,1]}
    responses=[{'f000':'positive','f001':'uncertain'}, {'f000':'positive','f001':'negative'}]
    calls=[]
    def call(phase,prior):
        calls.append((phase,prior)); return responses.pop(0)
    result=resolve_unit(unit,call)
    assert result['final']=={'f000':'positive','f001':'negative'}
    assert [c[0] for c in calls]==['primary','adjudication']
    result=resolve_unit(unit,lambda phase,prior:{'f000':'negative','f001':'positive'})
    assert not result['adjudicated']
    failed=resolve_unit(unit,lambda phase,prior:None)
    assert failed['status']=='failed' and failed['final'] is None


def fake_caller(tmp_path,transport):
    runtime=tmp_path/'runtime';(runtime/'receipts').mkdir(parents=True)
    cfg=dict(model_id='offline-fixture',max_input_tokens=16000,max_requests_per_second=1000000,
        prices=dict(accounted_input_upper_rate_per_million=.125,output_per_million=.5))
    class API:
        def __init__(self,settings):pass
        def count_payload(self,body):return dict(input_token_bound=500,exact_provider_count=True)
        def transport(self,body):return transport(body)
    return Caller(cfg,ScopedJournal(tmp_path/'ledger.sqlite3',cap=100,run_id='v6',run_cap=1),runtime,transport_factory=API)


def fake_response(model='offline-fixture'):
    return dict(model=model,status='completed',usage=dict(input_tokens=100,output_tokens=40),
        output=[dict(content=[dict(type='output_text',text='{"judgments":[{"id":"f000","status":"positive"}]}')])])


def test_paid_response_is_replayed_without_new_count_or_transport(tmp_path):
    calls=[]
    caller=fake_caller(tmp_path,lambda body:(calls.append(body) or fake_response()))
    unit=dict(key='ISC0000:batch0000');body=dict(max_output_tokens=100)
    one=caller.one(unit,'primary',body,0);two=caller.one(unit,'primary',body,0)
    assert one==two and len(calls)==1
    assert caller.journal.run_report()['requests']==1


def test_fatal_model_identity_mismatch_cannot_be_accepted_on_resume(tmp_path):
    caller=fake_caller(tmp_path,lambda body:fake_response('wrong-model'))
    with pytest.raises(SafetyStop):caller.one(dict(key='bad'), 'primary',dict(max_output_tokens=100),0)
    with pytest.raises(SafetyStop):caller.one(dict(key='bad'), 'primary',dict(max_output_tokens=100),0)


def test_timeout_preserves_charge_and_resume_never_resends_original(tmp_path):
    calls=[]
    def timeout(body):calls.append(body);raise TimeoutError()
    caller=fake_caller(tmp_path,timeout)
    unit=dict(key='timeout');body=dict(max_output_tokens=100)
    assert caller.one(unit,'primary',body,0) is None
    assert caller.one(unit,'primary',body,0) is None
    assert len(calls)==1 and caller.journal.run_report()['reserved_usd']>0


def test_budget_denial_never_dispatches(tmp_path):
    calls=[]
    caller=fake_caller(tmp_path,lambda body:calls.append(body))
    caller.journal.run_cap=1
    with pytest.raises(BudgetStop):caller.one(dict(key='budget'),'primary',dict(max_output_tokens=100),0)
    assert calls==[]


def test_smoke_gate_replay_keeps_original_smoke_cost_after_production_spends(tmp_path):
    from v6_completion_collection import freeze_smoke_gate
    path=tmp_path/'smoke_gate.json'
    freeze_smoke_gate(path,dict(passed=True,requests=12,measured_budget={'settled_usd':.01}))
    freeze_smoke_gate(path,dict(passed=True,requests=12,measured_budget={'settled_usd':5}))
    assert json.loads(path.read_text())['measured_budget']['settled_usd']==.01
