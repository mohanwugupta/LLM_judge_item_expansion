import json
import sqlite3

import pandas as pd
import pytest

from leuven_expansion.luna_source_judging import source_units, validate_complete
from leuven_expansion.hosted_support.journal import Journal, amend_cap, _jobs_hash


def test_source_only_union_preserves_condition_membership_and_ids():
    objects=[dict(object_id='o1',original_name='cat',generation_target='cat'),
             dict(object_id='o2',original_name='dog',generation_target='dog')]
    matrices={'A':pd.DataFrame({'F1':[1,0],'F2':[0,1]},index=['o1','o2']),
              'B':pd.DataFrame({'F1':[1,1]},index=['o1','o2'])}
    labels=pd.DataFrame({'description':['has fur','barks']},index=['F1','F2'])
    units=source_units(matrices,objects,labels)
    assert len(units)==3
    assert next(u for u in units if u['key']=='o1:F1')['conditions']==['A','B']
    assert not any(u['key']=='o1:F2' for u in units)
    assert {u['feature_id'] for u in units}=={0,1}


def test_missing_or_failed_cells_cannot_be_finalized_as_negative():
    expected=['a','b']
    with pytest.raises(ValueError):validate_complete(expected,{'a':{'resolution':{'final_feature_value':0}}})
    with pytest.raises(ValueError):validate_complete(expected,{'a':{'resolution':{'final_feature_value':0}},'b':{'resolution':{'final_feature_value':None}}})


def test_authorized_sixty_cap_preserves_spending_and_liabilities(tmp_path):
    p=tmp_path/'ledger.sqlite3'
    journal=Journal(p,cap=50)
    journal.reserve('old',1,{'request':'original'})
    journal.mark_sent('old');journal.finish('old',{'result':'old'},cost=.25)
    journal.reserve('unknown',.5,{'request':'pending'})
    auth=dict(authorized_by='user',total_usd=60,record='User authorized total $60')
    with sqlite3.connect(p) as db:before=db.execute('select * from jobs').fetchall()
    amendment=amend_cap(p,old_cap=50,new_cap=60,authorization=auth,amendment_id='cap60')
    with sqlite3.connect(p) as db:assert db.execute('select * from jobs').fetchall()==before
    assert Journal(p,cap=60).report()['remaining']==59.25
    assert amendment['jobs_before_sha256']==amendment['jobs_after_sha256']
    assert amend_cap(p,old_cap=50,new_cap=60,authorization=auth,amendment_id='cap60')==amendment
    with pytest.raises(ValueError):
        amend_cap(p,old_cap=60,new_cap=100,authorization=auth,amendment_id='bad')


def test_streamed_job_hash_matches_original_serialization(tmp_path):
    import hashlib
    p=tmp_path/'ledger.sqlite3';j=Journal(p,cap=50)
    j.reserve('unicode',.1,{'test':'\u00e9'})
    with sqlite3.connect(p) as db:
        rows=db.execute('SELECT * FROM jobs ORDER BY id').fetchall()
        assert _jobs_hash(db)==hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def test_budget_amendment_from_wal_ledger_has_standalone_backup(tmp_path):
    p=tmp_path/'ledger.sqlite3';Journal(p,cap=50)
    with sqlite3.connect(p) as db:db.execute('PRAGMA journal_mode=WAL')
    auth=dict(authorized_by='user',total_usd=60,record='User authorized $60')
    record=amend_cap(p,old_cap=50,new_cap=60,authorization=auth,amendment_id='wal60')
    with sqlite3.connect('file:'+record['backup_path']+'?mode=ro',uri=True) as db:
        assert db.execute('PRAGMA journal_mode').fetchone()[0]=='delete'
        assert db.execute('SELECT count(*) FROM jobs').fetchone()[0]==0


@pytest.mark.parametrize('disagree',[False,True])
def test_reuses_three_first_pass_prompts_and_conditional_three_adjudicators(disagree):
    from leuven_expansion.luna_source_judging import judge_unit
    class Client:
        def __init__(self):self.calls=0
        def generate(self,**kwargs):
            i=self.calls;self.calls+=1
            value=0 if disagree and i==0 else 4
            return json.dumps(dict(target_word='cat',feature_id=0,feature_value=value,
                confidence=.9,ambiguous=False,reason='Characteristic property.')),{}
    class Backend:
        def __init__(self):self.client=Client()
        def scope(self,key,role):return self.client
    backend=Backend()
    unit=dict(key='o1:F1',word_normalized='cat',original_name='cat',feature_id=0,feature_text='has fur')
    result=judge_unit(unit,backend,dict(protocol='test',model_id='test'))
    assert len(result['first_pass'])==3
    assert len(result['adjudicators'])==(3 if disagree else 0)
    assert backend.client.calls==(6 if disagree else 3)


def test_safety_halt_is_not_swallowed_as_a_parse_retry():
    from leuven_expansion.luna_source_judging import judge_unit,SafetyStop
    from leuven_expansion.luna_collection import RunHalted
    class Client:
        def generate(self,**kwargs):raise RunHalted('budget exhausted')
    class Backend:
        def scope(self,key,role):return Client()
    with pytest.raises(SafetyStop):
        judge_unit(dict(key='o1:F1',word_normalized='cat',original_name='cat',feature_id=0,feature_text='has fur'),Backend(),dict(protocol='test',model_id='test'))


def test_response_identity_constraints_preserve_scores_and_category_target():
    from leuven_expansion.luna_source_judging import SafeClient
    class Client:
        def generate(self,**kwargs):
            props=kwargs['response_format']['json_schema']['schema']['properties']
            assert props['target_word']['enum']==['mushrooms (vegetable)']
            assert props['feature_id']['enum']==[7]
            assert 'enum' not in props['feature_value']
            return 'unchanged raw response',{}
    client=SafeClient(Client(),dict(word_normalized='mushrooms (vegetable)',feature_id=7))
    assert client.generate(system_prompt='same prompt',user_prompt='same pair')[0]=='unchanged raw response'
