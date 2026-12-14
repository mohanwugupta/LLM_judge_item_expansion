import pandas as pd


def test_conditional_gates_require_both_environments_and_real_native_advantage():
    from semantic_retraining.functional_conditional import native_query_trigger
    assert not native_query_trigger(pd.DataFrame([{'environment':'human_unified','difference':-.02,'ci_high':-.01}]))
    frame=pd.DataFrame([{'environment':e,'difference':-.02,'ci_high':-.01} for e in ['human_unified','v6']])
    assert native_query_trigger(frame)
    frame.loc[1,'difference']=.02
    assert not native_query_trigger(frame)


def test_forecast_keeps_conditional_maxima_and_full_schedules():
    from semantic_retraining.functional_pipeline import resource_forecast
    r=resource_forecast(1.,2.,192,96)
    assert r['controller_epochs']==40 and r['application_passes']==80
    assert r['conditional_control_maximum']==32
    assert r['conservative_cpu_seconds']>=2*(224*40+96*80*2)


def test_reports_never_claim_external_validation_from_compatibility_counts():
    from semantic_retraining.functional_reporting import external_interpretation
    text=external_interpretation([{'dataset':'old','retained':658,'total':1228,'passed':True,
        'independence_gate':{'passed':False,'unused_eligible_items':6}}])
    assert 'not established' in text and '6' in text


def test_prospective_design_balances_response_and_mechanism_contrast_signs():
    from semantic_retraining.functional_reporting import select_prospective_candidates
    rows=[dict(reference_delta=sign,predicted_effect=contrast*(.1+i/100),seed_robustness=1.)
        for sign in [-1,1] for contrast in [-1,1] for i in range(5)]
    f=pd.DataFrame(rows); selected=select_prospective_candidates(f)
    assert len(selected)==16
    assert (selected.reference_delta>0).sum()==8
    assert (selected.predicted_effect>0).sum()==8
    missing=f[~((f.reference_delta>0)&(f.predicted_effect<0))]
    balanced=select_prospective_candidates(missing)
    assert len(balanced)==8
    assert (balanced.reference_delta>0).sum()==(balanced.reference_delta<0).sum()
    assert (balanced.predicted_effect>0).sum()==(balanced.predicted_effect<0).sum()
