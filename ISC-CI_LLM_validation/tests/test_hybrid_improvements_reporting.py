import numpy as np
import pandas as pd


def test_eight_figures_have_source_data_and_pixel_validation(tmp_path,monkeypatch):
    from semantic_retraining import hybrid_improvements_study as s
    from semantic_retraining.hybrid_improvements_reporting import figures
    monkeypatch.setattr(s,'REPORT',tmp_path)
    rows=[]
    for env in ['human_original','human_unified','v6','nova']:
        for cond in ['Q0_native','Q1_explicit','Q2_oof','Q3_explicit','Q4_oof','P_cardinality','P_product']:
            for task in ['similarity','induction']:
                rows.append(dict(family=env+'_ISC64_'+cond,task=task,pearson_r=.4+len(cond)/100,seed=0,dataset='toy'))
    tables=dict(performance=pd.DataFrame(rows),reconstruction=pd.DataFrame(dict(environment=['v6','v6'],mode=['known','oof'],mse=[.01,.1])),
        integration=pd.DataFrame(dict(rule=['context','adaptive','gate'],excess_brier=[0,.01,.02],semantic_level=['intact']*3,context_level=['intermediate']*3)),
        pooling=pd.DataFrame(dict(representation=['ISC64','PCA64'],distance=[.01,.02],query_target_mse=[.1,.2])),adoption=pd.DataFrame(dict(eligible=[False])))
    figures(tables)
    manifest=s.read(tmp_path/'figure_manifest.json')
    assert len(manifest)==8 and all(r['nonblank'] for r in manifest)
    assert len(list((tmp_path/'figures').glob('*_source.csv')))==8
    assert len(list((tmp_path/'figures').glob('*.pdf')))==8
    first=(tmp_path/'figure_manifest.json').read_bytes();figures(tables)
    assert (tmp_path/'figure_manifest.json').read_bytes()==first
    path=tmp_path/'figures/figure_01.png';path.write_bytes(path.read_bytes()+b'changed')
    import pytest
    with pytest.raises(ValueError):figures(tables)


def test_numerical_reports_resume_without_overwriting_frozen_text(tmp_path,monkeypatch):
    import json
    from semantic_retraining import hybrid_improvements_study as s
    from semantic_retraining.hybrid_improvements_reporting import reports
    out=tmp_path/'artifacts';report=tmp_path/'reports';out.mkdir();report.mkdir();monkeypatch.setattr(s,'OUTPUT',out);monkeypatch.setattr(s,'REPORT',report)
    (out/'resource_profile.json').write_text(json.dumps({'estimated_training_hours':1.0}))
    (out/'fit_manifest.json').write_text(json.dumps({'jobs':[]}));(out/'conditional').mkdir();(out/'conditional/complete.json').write_text(json.dumps({'combined':False}))
    (out/'pooling_analysis/x').mkdir(parents=True);pd.DataFrame(dict(representation=['ISC64'],exact_collision_pairs=[0])).to_csv(out/'pooling_analysis/x/exact_collision_counts.csv',index=False)
    pd.DataFrame(dict(holm_p=[.4])).to_csv(report/'paired_contrasts.csv',index=False);pd.DataFrame(dict(holm_p=[.4])).to_csv(report/'direct_interactions.csv',index=False)
    pd.DataFrame(dict(robust_opposition=[False],plausibility_screen=[False])).to_csv(report/'novel_predictions.csv',index=False)
    perf=pd.DataFrame(dict(family=['v6_ISC64_Q0_native'],task=['similarity'],pearson_r=[.4]));gates=pd.DataFrame(dict(environment=['v6'],component=['Q1_explicit'],difference=[0.],ci_low=[-.01],ci_high=[.01],eligible=[False]))
    tables=dict(performance=perf,adoption=gates,reconstruction=pd.DataFrame(dict(environment=['v6'],mode=['oof'],mse=[.1])))
    reports(tables);p=report/'EXPERIMENT_3_1_CONTEXT_APPLICATION.md';before=p.read_bytes();reports(tables)
    assert p.read_bytes()==before and b'Falsifiable Prediction' in before
    p.write_text('changed')
    import pytest
    with pytest.raises(ValueError):reports(tables)
