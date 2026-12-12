import pandas as pd
import pytest
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from semantic_retraining import environment_interactions_reporting as reporting
from semantic_retraining import environment_interactions_publication as publication


def test_undefined_estimates_are_not_zero_filled_for_figures():
    data=pd.DataFrame({'label':['a','b'],'value':[.2,float('nan')]})
    labels,values=reporting.finite_plot_values(data,'label','value')
    assert labels==['a'] and values.tolist()==[.2]
    with pytest.raises(ValueError,match='defined'):reporting.finite_plot_values(data.iloc[1:],'label','value')


def test_html_escapes_source_text():
    html=reporting.html_section('Title <test>','A <script> is text',pd.DataFrame({'result':['<unsafe>']}))
    assert '<script>' not in html and '&lt;script&gt;' in html
    assert '&lt;unsafe&gt;' in html


def test_publication_preserves_final_native_states_and_excludes_partial_runtime_files():
    assert publication.include_member('A/models/a/epoch_0400/training_state.pt')
    assert publication.include_member('B/models/a/epoch_040/model.pt')
    assert not publication.include_member('A/models/a/epoch_0100/training_state.pt')
    assert not publication.include_member('coordinator.log')
    assert not publication.include_member('runner_lock/.lock')
    assert publication.include_member('C/validation/workstream_c_red.log')
    assert publication.include_member('E/tdd/green_regression.log')


@pytest.fixture
def completed_reports(tmp_path, monkeypatch):
    from leuven_expansion import stage1_collection as io
    out = tmp_path/'artifacts'; report = tmp_path/'reports'
    out.mkdir(); report.mkdir()
    def read(p):
        return json.loads(Path(p).read_text())
    def done(folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        if not (folder/'complete.json').exists():
            return False
        for p, h in read(folder/'complete.json')['files'].items():
            if io.sha(Path(p)) != h:
                raise ValueError('Changed completed output')
        return True
    def finish(folder, extra_files=(), **metadata):
        files = [p for p in Path(folder).iterdir() if p.is_file() and p.name != 'complete.json'] + list(extra_files)
        io.freeze(Path(folder)/'complete.json', dict(files={str(p):io.sha(p) for p in files}, **metadata))
    s = SimpleNamespace(OUTPUT=out, REPORT=report, done=done, finish=finish, read=read,
                        verify=lambda: None, budget=lambda: None)
    monkeypatch.setattr(reporting, 'study', s)
    def csv(name, rows, columns=None):
        p = report/name; p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=columns).to_csv(p, index=False)
    def fragment(name, text):
        p = report/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    for workstream in 'ABCDE':
        p = out/'workstreams'/workstream; p.mkdir(parents=True)
        (p/'status.json').write_text(json.dumps(dict(complete=True)))
    csv('A/experience_summary.csv', [dict(environment='v6', policy=p, draw=-1,
        context_prior_entropy_bits=h, effective_contexts=e, posterior_entropy_bits=1.,
        query_membership_uncertainty_bits=.2, episodes=8192) for p,h,e in [('A0_uniform',5.,32),('A2_specificity',4.,16)]])
    csv('A/behavior_statistics.csv', [dict(family='A_v6_A2_specificity_native', task='induction', dataset='test', pearson_r=.47)])
    csv('A/computational_summary.csv', [dict(model=f'A_v6_A2_specificity_seed{seed}', mechanism=m,
        evaluation_distribution='common_uniform', excess_brier=v, excess_logloss=v*2, context_kl=.1)
        for seed in range(4) for m,v in [('native',.03),('explicit',.01)]])
    (out/'A').mkdir()
    (out/'A/manifest.json').write_text(json.dumps(dict(jobs=[dict(id=f'A_v6_A2_specificity_seed{seed}',
        environment='v6',policy='A2_specificity',seed=seed,draw=-1) for seed in range(4)])))
    csv('A/paired_contrasts.csv', [dict(task='induction', dataset='test', a='native_policy', b='native_uniform',
        metric='pearson_r', difference=.0123, ci_low=-.04, ci_high=.06, holm_p=.8)])
    for name in ['paired_computational_intervals', 'prior_mechanism_interactions']:
        csv('A/'+name+'.csv', [dict(environment='v6', policy='A2_specificity', metric='excess_brier' if 'computational' in name else 'pearson_r',
            difference=.02, ci_low=-.01, ci_high=.05, status='defined', valid_bootstrap_draws=2000)])
    recon = []
    query = []
    for scope in ['frozen', 'heldout']:
        for rep in ['ISC64', 'PCA64_matched']:
            for decoder in ['linear','logistic','nonlinear']:
                metadata = dict(environment='v6', representation=rep, decoder=decoder, scope=scope,
                                mode='oof', partition='stratified_draw0', draw=0, seed=0)
                recon.append(dict(metadata, feature='f0', brier=.2 if rep=='ISC64' else .1,
                    balanced_brier=.24, prevalence_normalized_brier=.8, balanced_accuracy=.7))
                query.append(dict(metadata, episode=0, pathway='reconstructed_memberships',
                    query_brier_excess=.04 if rep=='ISC64' else .02, query_log_loss_excess=.1))
    csv('B/reconstruction.csv', recon); csv('B/query_diagnostics.csv', query)
    csv('B/calibration.csv', [dict(environment='v6', representation='ISC64', decoder='linear', scope='heldout', mode='oof',
                                  feature='f0', bin=0, n=8, prediction=.1, observed=.2)])
    csv('B/paired_contrasts.csv', [dict(environment='v6', comparison='ISC64_minus_PCA64_matched',
        decoder='linear', partition_family='stratified', metric='brier', difference=.1, ci_low=.01, ci_high=.2,
        replication_status='two_draw_four_seed', valid_bootstrap_draws=2000)])
    csv('C/interaction_estimates.csv', [dict(family='B1', mechanism='PCA64CI', stage='CI', outcome='behavioral',
        interaction_family='environment_x_mechanism', task='induction', dataset='test', metric='paper_statistic',
        estimate=.0789, ci_low=-.1, ci_high=.2, holm_p=.9, shared_items=30, finite_replicates=2000)])
    csv('C/coverage_audit.csv', [dict(environment='B1', mechanism='PCA64CI', stage='CI', status='verified_reuse')])
    csv('C/coverage_observed.csv', [dict(family='B1', mechanism='PCA64CI', stage='CI', task='induction', dataset='test', total_items=30, defined_items=30)])
    csv('D/validity.csv', [dict(environment=e, family=f, draw=i, variant='source_k10' if e=='v6' else 'unrestricted',
        valid=False, primary_valid=False, bridge_drop=.0294 if e=='v6' else .0233, adjusted_bridge=.5,
        net_displacement=2956 if e=='v6' else 15248, target_displacement=3636 if e=='v6' else 15248,
        control_movement=.239, bridge_separation=.011 if e=='v6' else .007,
        stop_reasons='registered_feasibility_failure') for e in ['v6','nova'] for f in ['D1cross','D2matchedrandom'] for i in range(3)])
    for name in ['task_contrasts','task_interactions']:
        csv('D/'+name+'.csv', [], ['environment','mechanism','task','analysis_stratum','metric','difference','ci_low','ci_high','status'])
    csv('E/computational_old_vs_new.csv', [dict(metric='excess_logloss', difference_old=np.nan,
        p_centered_bootstrap_old=.001, difference=.02, p_centered_bootstrap=.4)])
    csv('E/paired_computational_contrasts.csv', [dict(metric='excess_logloss', difference=.02,
        ci_low=-.01, ci_high=.04, status='defined', valid_bootstrap_draws=2000)])
    csv('E/adoption_outcomes.csv', [dict(environment='v6', component='Q1_explicit', task='induction', dataset='test',
        classification='inconclusive_precision', shared_coverage=1., difference=.01, ci_low=-.06, ci_high=.08)])
    csv('E/adoption_gates.csv', [dict(environment='v6', component='Q1_explicit', eligible=False,
        computational_improvement=False, behavioral_noninferiority=False, coverage_pass=True)])
    csv('E/independent_query_application_status.csv', [dict(id=f'{e}_{m}_{seed}', environment=e, membership=m,
        seed=seed, status='completed', converged=True) for e in ['human_unified','v6']
        for m in ['explicit','known','oof'] for seed in range(4)])
    for name in ['independent_query_computational','independent_query_behavior']:
        csv('E/'+name+'.csv', [dict(environment='v6', membership='explicit', a='E3_explicit', b='Q1_explicit',
            metric='excess_brier', difference=.002, ci_low=.001, ci_high=.003, convergence_pass=True,
            analytical_superiority_interpretable=True, model_seeds=4, valid_bootstrap_draws=2000)])
    for workstream in ['B','C','D']:
        fragment(workstream+'/RESULTS.md', f'# {workstream} Numerical Findings\nActual fixture estimate 0.0789.\n<script>not executable</script>\n')
    for name in ['STATISTICAL_REPAIR_REPORT','ADOPTION_GATE_AUDIT','INDEPENDENT_QUERY_APPLICATION']:
        fragment('E/'+name+'.md', '# '+name+'\nActual source fragment, not a success claim.\n')
    events = []
    monkeypatch.setattr(reporting, '_final_statistics', lambda: events.append('statistics') or dict(status='complete'))
    def novel():
        events.append('novel')
        csv('novel_predictions.csv', [dict(condition='A2_specificity', robust_opposition=False,
            native_margin=.1, modified_margin=.2, status='preliminary_disagreement_prediction_not_human_validated')])
    monkeypatch.setattr(reporting, 'novel_predictions', novel)
    return s, events


def test_final_reports_ten_figure_bundles_and_explicit_d_scientific_stop(completed_reports):
    s, events = completed_reports
    result = reporting.reports()
    assert events == ['statistics','novel']
    assert len(reporting.ROOT_REPORTS) == 10
    for name in reporting.ROOT_REPORTS:
        assert (s.REPORT/name).is_file()
    manifest = s.read(s.REPORT/'figure_manifest.json')
    assert [f['figure'] for f in manifest] == list(range(1,11))
    assert all(f['nonblank'] and len(f['files']) == 3 for f in manifest)
    for figure in manifest:
        assert {Path(p).suffix for p in figure['files']} == {'.png','.pdf','.csv'}
    stop = manifest[7]
    assert stop['scientific_status'] == 'scientific_stop'
    assert 'UNTESTED' in stop['title']
    data = pd.read_csv(next(p for p in stop['files'] if p.endswith('.csv')))
    assert not any(c in data for c in ['difference','behavioral_effect','task_effect'])
    assert set(data['data_kind']) == {'feasibility_diagnostic_not_behavior'}
    html = (s.REPORT/'index.html').read_text()
    assert '<script>' not in html and '&lt;script&gt;' in html
    assert '0.0789' in html and 'UNTESTED' in html
    assert '0.0123' in (s.REPORT/'EXPERIMENT_1_6_CONTEXT_SAMPLING.md').read_text()
    assert 'registered feasibility' in (s.REPORT/'EXPERIMENT_1_4_CROSS_CATEGORY_STRUCTURE.md').read_text().lower()
    assert result['complete']


def test_completed_report_resume_does_not_regenerate_or_overwrite(completed_reports, monkeypatch):
    s, events = completed_reports
    reporting.reports()
    paths = [s.REPORT/'index.html', s.REPORT/'figure_manifest.json', s.REPORT/'figures/figure_08.png']
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
    monkeypatch.setattr(reporting, 'save_figure', lambda *a, **k: pytest.fail('Completed figure regenerated'))
    reporting.reports()
    assert before == [(p.read_bytes(),p.stat().st_mtime_ns) for p in paths]
    assert events == ['statistics','novel']
    (s.REPORT/'D/validity.csv').write_text('changed')
    with pytest.raises(ValueError, match='[Cc]hanged|hash'):
        reporting.reports()


def test_incomplete_workstream_or_unknown_b_contract_blocks_finalization(completed_reports):
    s, events = completed_reports
    p = s.OUTPUT/'workstreams/B/status.json'; p.write_text(json.dumps(dict(complete=False)))
    with pytest.raises(ValueError, match='[Ii]ncomplete.*B'):
        reporting.reports()
    assert not events and not (s.REPORT/'index.html').exists()
    p.write_text(json.dumps(dict(complete=True)))
    (s.REPORT/'B/reconstruction.csv').write_text('wrong_column\n0.3\n')
    with pytest.raises(ValueError, match='B.*contract|contract.*B'):
        reporting.reports()
    assert 'novel' not in events


def test_figure_resume_hashes_sources_and_never_invents_undefined_estimates(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, 'study', SimpleNamespace(REPORT=tmp_path))
    source = tmp_path/'input.csv'; source.write_text('x\n1\n')
    frame = pd.DataFrame(dict(label=['defined','undefined'], value=[.3,np.nan]))
    a = reporting.save_figure(1,'Test',frame,'label','value',[source])
    png = tmp_path/'figures/figure_01.png'; before = png.stat().st_mtime_ns
    b = reporting.save_figure(1,'Test',frame,'label','value',[source])
    assert a == b and png.stat().st_mtime_ns == before
    assert a['undefined_rows_not_zero_filled'] == 1
    source.write_text('x\n2\n')
    with pytest.raises(ValueError, match='[Cc]hanged|hash'):
        reporting.save_figure(1,'Test',frame,'label','value',[source])


def test_accessibility_query_join_requires_full_paired_identity():
    keys = dict(scope='heldout',environment='v6',partition='stratified_draw0',draw=0,seed=0,
                representation='ISC64',decoder='linear',mode='oof')
    a = pd.DataFrame([dict(keys, feature='f', balanced_brier=.2)])
    b = pd.DataFrame([dict(keys, episode=0,pathway='reconstructed_memberships',query_brier_excess=.03)])
    result = reporting.accessibility_query_pairs(a,b)
    assert result.query_brier_excess.tolist() == [.03]
    b['partition'] = 'other_partition'
    with pytest.raises(ValueError, match='[Pp]air|identity'):
        reporting.accessibility_query_pairs(a,b)


def test_final_statistics_waits_for_all_readouts(monkeypatch):
    from semantic_retraining import environment_interactions_sampling_statistics as stats
    calls = []
    monkeypatch.setattr(stats,'run',lambda: calls.append('A') or dict(status='complete'))
    monkeypatch.setattr(stats,'independent_query_summary',lambda: calls.append('E') or dict(status='awaiting_all_24_readouts'))
    with pytest.raises(ValueError,match='readout|E3'):
        reporting._final_statistics()
    assert calls == ['A','E']


def test_readout_single_seed_estimates_cannot_be_called_four_seed_primary(completed_reports):
    s,_ = completed_reports
    path=s.REPORT/'E/independent_query_computational.csv'
    f=pd.read_csv(path);f['model_seeds']=1;f.to_csv(path,index=False)
    with pytest.raises(ValueError,match='four|Four|seed'):
        reporting.reports()


def test_failed_readout_convergence_cannot_support_analytical_superiority(completed_reports):
    s,_ = completed_reports
    path=s.REPORT/'E/independent_query_computational.csv'
    f=pd.read_csv(path);f['convergence_pass']=False;f.to_csv(path,index=False)
    with pytest.raises(ValueError,match='convergence|superiority'):
        reporting.reports()


def test_scatter_requires_defined_accessibility_not_just_defined_query_error(tmp_path,monkeypatch):
    monkeypatch.setattr(reporting,'study',SimpleNamespace(REPORT=tmp_path))
    f=pd.DataFrame(dict(label=['undefined accessibility'],value=[.2],access=[np.nan]))
    with pytest.raises(ValueError,match='defined|paired'):
        reporting.save_figure(1,'No paired estimates',f,'label','value',mode='scatter',x='access')


def test_pending_b_jobs_block_finalization_even_if_outer_status_is_wrong(completed_reports):
    s,events=completed_reports
    path=s.OUTPUT/'B/progress.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(pending=['native_isc_unfinished'],complete_jobs=1,total_jobs=144)))
    with pytest.raises(ValueError,match='B|pending'):
        reporting.reports()
    assert not events


def test_sampling_figure_uses_manifest_ids_and_balanced_policy_family_summaries():
    jobs=[];rows=[]
    for draw in [-1,0,1,2]:
        for seed in range(4):
            ident=f'opaque-model-{draw}-{seed}'
            policy='A2_specificity' if draw==-1 else f'A2_specificity_shuffled{draw}'
            jobs.append(dict(id=ident,environment='v6',policy=policy,draw=draw,seed=seed))
            for distribution in ['own','common_uniform']:
                for mechanism in ['native','explicit']:
                    rows.append(dict(model=ident,mechanism=mechanism,evaluation_distribution=distribution,
                        excess_brier=.01+seed*.001+max(0,draw)*.0001,excess_logloss=.03,context_kl=.2))
    result=reporting.sampling_computational_points(pd.DataFrame(rows),pd.DataFrame(jobs))
    assert len(result)==8
    shuffled=result[result.policy_family.eq('A2_specificity_shuffled')]
    assert shuffled.model_count.eq(12).all() and shuffled.independent_prior_draws.eq(3).all()
    assert shuffled.network_seeds.eq(4).all()
    assert shuffled.excess_brier.tolist()==pytest.approx([.0116]*4)
    assert not any(c in result for c in ['ci_low','ci_high'])
    broken=pd.DataFrame(rows);broken.loc[0,'model']='unregistered-id'
    with pytest.raises(ValueError,match='manifest|[Uu]nregistered'):
        reporting.sampling_computational_points(broken,pd.DataFrame(jobs))


def test_undefined_contrast_cannot_keep_a_finite_interval(completed_reports):
    s,_=completed_reports
    path=s.REPORT/'C/interaction_estimates.csv'
    f=pd.read_csv(path);f['estimate']=np.nan;f.to_csv(path,index=False)
    with pytest.raises(ValueError,match='[Uu]ndefined'):
        reporting.reports()


def test_full_figure_two_contract_is_four_panels_twenty_bars(completed_reports):
    s,_=completed_reports
    jobs=[];values=[]
    for environment in ['human_unified','v6']:
        for base in ['A2_specificity','A5_cross_category']:
            for draw in [-1,0,1,2]:
                for seed in range(4):
                    policy=base if draw==-1 else base+f'_shuffled{draw}'
                    ident=f'opaque_{len(jobs)}'
                    jobs.append(dict(id=ident,environment=environment,policy=policy,draw=draw,seed=seed))
                    for distribution in ['own','common_uniform']:
                        for mechanism in ['native','explicit','uniform_native','uniform_explicit','uniform_posterior_reweighted']:
                            values.append(dict(model=ident,mechanism=mechanism,evaluation_distribution=distribution,
                                               excess_brier=.01,excess_logloss=.03,context_kl=.2))
    (s.OUTPUT/'A/manifest.json').write_text(json.dumps(dict(jobs=jobs)))
    pd.DataFrame(values).to_csv(s.REPORT/'A/computational_summary.csv',index=False)
    tables,_,_=reporting._load_sources()
    spec=reporting.figure_specs(tables)[1]
    assert len(spec['frame'])==80
    assert spec['frame'].groupby('panel').size().tolist()==[20]*4
    assert not any(c in spec['frame'] for c in ['ci_low','ci_high'])


def test_all_undefined_scientific_figure_uses_availability_not_missing_panel(completed_reports):
    tables,_,_=reporting._load_sources()
    for column in ['estimate','ci_low','ci_high']:
        tables['c_interactions'][column]=np.nan
    spec=reporting.figure_specs(tables)[5]
    assert spec['mode']=='diagnostic' and spec['scientific_status']=='undefined'
    assert spec.get('panel') is None
    assert set(spec['frame'].data_kind)=={'availability_diagnostic_not_effect'}


def test_scatter_does_not_overlap_per_point_text_labels(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    monkeypatch.setattr(reporting,'study',SimpleNamespace(REPORT=tmp_path))
    monkeypatch.setattr(Axes,'annotate',lambda *a,**k: pytest.fail('Use categorical legends, not overlapping per-point text'))
    f=pd.DataFrame(dict(label=['long full identity 1','long full identity 2'],value=[.1,.1],access=[.2,.2],
        representation=['ISC64','PCA64'],decoder=['linear','nonlinear']))
    result=reporting.save_figure(1,'Paired points',f,'label','value',mode='scatter',x='access')
    assert result['nonblank']


@pytest.mark.parametrize('triggered',[False,True])
def test_optional_sampling_cross_fragment_manifest_and_tables_are_source_hashed(completed_reports,triggered):
    s,_=completed_reports
    folder=s.REPORT/'C_sampling_cross';folder.mkdir()
    (folder/'RESULTS.md').write_text('# Conditional Sampling Cross\nObserved entropy shift 0.123 bit; direct interaction 0.0042.\n')
    (folder/'manifest.json').write_text(json.dumps(dict(triggered=triggered,status='completed' if triggered else 'not_triggered',
        primary_fits=212,maximum_conditional_ci_fits=12,new_ci_fits=12 if triggered else 0)))
    table=folder/'interaction_estimates.csv'
    pd.DataFrame([dict(contrast='environment_x_sampling',estimate=.0042,ci_low=-.001,ci_high=.01)]).to_csv(table,index=False)
    reporting.reports()
    for name in ['EXPERIMENT_2_6_ENVIRONMENT_MECHANISM_INTERACTIONS.md','EXPERIMENT_COVERAGE_MANIFEST.md','THEORETICAL_SYNTHESIS.md']:
        text=(s.REPORT/name).read_text()
        assert '0.123' in text and '0.0042' in text
        assert ('Triggered: yes' if triggered else 'Triggered: no') in text
        assert '212' in text and '12' in text
    sources=s.read(s.REPORT/'reporting_sources.json')['sources']
    assert all(str(p) in sources for p in folder.iterdir())
    assert len(s.read(s.REPORT/'figure_manifest.json'))==10
    table.write_text('changed')
    with pytest.raises(ValueError,match='[Cc]hanged|hash'):
        reporting.reports()


def test_late_optional_cross_cannot_silently_leave_completed_report_stale(completed_reports):
    s,_=completed_reports
    reporting.reports()
    folder=s.REPORT/'C_sampling_cross';folder.mkdir()
    (folder/'RESULTS.md').write_text('# Newly completed optional scope\n')
    with pytest.raises(ValueError,match='optional|C6|inventory'):
        reporting.reports()
