import numpy as np
import pandas as pd
import pytest
from v5_semantic_feasibility import retrieve,guard_flags,coverage_opportunities,request_accounting


def test_exhaustive_and_knn_exclude_self_and_reciprocal_duplicates():
    e=np.array([[1.,0.],[.99,.1],[0.,1.],[-1.,0.]])
    result=retrieve(e,minimum=.6,k=3,block_size=2)
    assert len(result)==6 and (result.a<result.b).all()
    assert not result.duplicated(['a','b']).any()
    assert len(result[result.cosine>=.6])==1
    other=retrieve(e,minimum=.6,k=3,block_size=4)
    pd.testing.assert_frame_equal(result,other)


def test_guards_preserve_negation_qualifiers_and_oppositions():
    f=guard_flags('has a tail','has no tail');assert f['negation_mismatch']
    assert guard_flags('is red','can be red')['qualifier_mismatch']
    assert guard_flags('has a long tail','has a short tail')['potential_opposition']
    assert guard_flags('has legs','has four legs')['quantity_mismatch']
    assert guard_flags('has a wooden handle','is made of wood')['part_scope_mismatch']
    assert not any(guard_flags('has a bib front','a bib front').values())


def test_opportunities_are_conditional_not_merges_and_exclude_same_object():
    x=np.array([[1,0,1],[0,1,0],[0,0,1]],dtype=np.int8)
    before=x.copy();p=pd.DataFrame({'a':[0,0],'b':[1,2],'cosine':[.95,.96]})
    result=coverage_opportunities(x,p)
    assert result['singletons_with_cross_object_candidate']==2
    assert result['singletons_pair_union_ge2']==2
    assert np.array_equal(x,before)


def test_no_transitive_coverage_is_claimed_from_retrieval_chain():
    x=np.eye(3,dtype=np.int8)
    pairs=pd.DataFrame({'a':[0,1],'b':[1,2],'cosine':[.99,.99]})
    result=coverage_opportunities(x,pairs)
    assert result['singletons_pair_union_ge2']==3
    assert result['singletons_pair_union_ge3']==0


def test_nearest_neighbor_ties_use_stable_feature_order():
    result=retrieve(np.ones((4,3)),minimum=.6,k=1,block_size=2)
    neighbors=result[result.min_rank<=1]
    assert list(zip(neighbors.a,neighbors.b))==[(0,1),(0,2),(0,3)]


def test_cost_bounds_use_actual_payload_and_never_claim_exact_luna_counts():
    cfg={'model_id':'gpt-6-luna','api_format':'responses','reasoning_effort':'low',
        'supports_seed':False,'supports_temperature':False,
        'token_counting':{'method':'provider_count_required_v1','framing_margin_tokens':256},'max_input_tokens':16000}
    result=request_accounting('has a tail','has no tail',cfg)
    assert result['input_bound']>=result['payload_bytes']+256
    assert result['exact_provider_count'] is False


def test_budget_snapshot_is_read_only_and_keeps_uncertain_reservations(tmp_path):
    import sqlite3,hashlib
    from v5_semantic_feasibility import ledger_snapshot
    p=tmp_path/'ledger.sqlite3'
    with sqlite3.connect(p) as db:
        db.executescript("CREATE TABLE metadata(key TEXT,value TEXT); CREATE TABLE jobs(state TEXT,cost INTEGER,bound INTEGER);")
        db.execute('INSERT INTO metadata VALUES (?,?)',('cap',str(10*10**12)))
        db.executemany('INSERT INTO jobs VALUES (?,?,?)',[('complete',2*10**12,3*10**12),('abandoned_reserved',None,5*10**11)])
    before=hashlib.sha256(p.read_bytes()).hexdigest();record=ledger_snapshot(p)
    assert record['remaining_usd']==7.5 and record['reserved_usd']==.5
    assert hashlib.sha256(p.read_bytes()).hexdigest()==before


def test_three_judge_cost_uses_three_prior_response_adjudication_bound():
    from v5_semantic_feasibility import forecast,config
    p=pd.DataFrame(dict(input_bound=[1000,1100],surrogate_input=[500,600],
        adjudication_input_bound=[2000,2100],panel_adjudication_input_bound=[4000,4100]))
    prices={'accounted_input_upper_rate_per_million':.125,'output_per_million':.5}
    r=forecast(p,{'prices':prices},{'remaining_usd':10})
    first=(1100*.125+2*config()['scenario_primary_output_tokens']*.5)/1e6
    adjud=(8100*.125+2*config()['scenario_adjudication_output_tokens']*.5)/1e6
    assert r['three_judge_plus20pct_adjudication_2pct_retry_scenario_usd']==pytest.approx((3*first+.2*adjud)*1.02)


def test_offline_wheel_recovery_uses_only_matching_cached_artifacts(tmp_path):
    import zipfile
    from recover_v5_cached_wheels import recover
    cache=tmp_path/'cache';cache.mkdir();destination=tmp_path/'wheels'
    requirements=tmp_path/'requirements.txt';requirements.write_text('toy-package==1.0\n')
    with zipfile.ZipFile(cache/'cached.body','w') as z:
        z.writestr('toy_package-1.0.dist-info/METADATA','Name: toy-package\nVersion: 1.0\n')
        z.writestr('toy_package-1.0.dist-info/WHEEL','Wheel-Version: 1.0\nTag: py3-none-any\n')
    recover(cache,destination,requirements)
    assert (destination/'toy_package-1.0-py3-none-any.whl').is_file()
    requirements.write_text('missing-package==1.0\n')
    with pytest.raises(ValueError,match='absent from local cache'):recover(cache,destination,requirements)
