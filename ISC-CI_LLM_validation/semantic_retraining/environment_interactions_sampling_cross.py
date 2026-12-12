"""Prespecified C6: conditional B1 context x locked actual-V6 A5 exposure."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study, environment_interactions_sampling as a
from . import environment_interactions_mechanisms as c, environment_interactions_sampling_statistics as stats
from .environment_interactions_controls import query_diagnostics, correct_families

COEFFICIENTS = {'B1_A5': 1, 'B1_uniform': -1, 'actual_A5': -1, 'actual_uniform': 1}


def locations():
    return study.OUTPUT/'C_sampling_cross', study.REPORT/'C_sampling_cross'


def validate_inventory(actual, null, prior):
    if not actual.index.equals(null.index) or not actual.columns.equals(null.columns):
        raise ValueError('B1 object/feature identities differ from actual V6')
    a.validate_prior(prior, actual.shape[1])
    if not np.isclose(np.sum(prior), 1):raise ValueError('Locked actual prior is not normalized')


def cross_jobs(references, prior, output):
    if sorted((r['draw'], r['seed']) for r in references) != [(d, s) for d in range(3) for s in range(4)]:
        raise ValueError('Complete B1 draw/seed inventory required')
    return [dict(id=f"C6_B1_draw{r['draw']}_A5_seed{r['seed']}", kind='CI', environment='v6',
                 policy='A5_cross_category', draw=r['draw'], seed=r['seed'], matrix=r['matrix'],
                 reference=r['checkpoint'], prior=prior['prior'], prior_sha256=prior['prior_sha256'],
                 directory=str(Path(output)/'models'/f"C6_B1_draw{r['draw']}_A5_seed{r['seed']}")) for r in references]


def prepare():
    """Freeze only inputs/design now; do not inspect A5 neural or human outcomes."""
    output, report = locations(); output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = output/'manifest.json'
    if path.exists():
        record = study.read(path); c.verify_sources(record['sources']); return record
    ap, cp = study.OUTPUT/'A/manifest.json', study.OUTPUT/'C/manifest.json'
    am, cm = study.read(ap), study.read(cp)
    prior = next(p for p in am['policies'] if p['environment']=='v6' and p['policy']=='A5_cross_category')
    actual = [m for m in cm['models'] if m['environment']=='B0' and m['representation']=='ISC64']
    nulls = [m for m in cm['models'] if m['family']=='B1' and m['representation']=='ISC64' and m['stage']=='CI']
    planned = cross_jobs(nulls, prior, output)
    actual_a5 = [j for j in am['jobs'] if j['environment']=='v6' and j['policy']=='A5_cross_category']
    if sorted(j['seed'] for j in actual_a5)!=list(range(4)) or sorted(m['seed'] for m in actual)!=list(range(4)):
        raise ValueError('Four paired actual uniform/A5 references required')
    if any((Path(j['directory'])/'checkpoint.pt').exists() or list(Path(j['directory']).glob('epoch_*')) for j in actual_a5):
        raise ValueError('Conditional selection must be frozen before A5 training')
    base = pd.read_csv(actual[0]['matrix'], index_col=0); p = np.load(prior['prior'])
    sources = {str(q):io.sha(q) for q in [ap, cp, study.CONFIG, study.DOC/'SAMPLING_CROSS_SPECIFICATION.md']}
    sources[prior['prior']] = prior['prior_sha256']; c.verify_sources(sources)
    frozen = {}
    for m in actual+nulls:
        model, matrix = c._validated_model(m); validate_inventory(base, matrix, p)
        embedding = model.input_to_independent.weight.detach()
        if m['family']=='B0':frozen[m['seed']] = embedding.clone()
        elif not torch.equal(embedding, frozen[m['seed']]):raise ValueError('B1 CI reference changed original V6 ISC')
        for k in ['matrix','checkpoint']:sources[m[k]] = cm['sources'][m[k]]
    cells = [dict(m, cell=cell) for cell, refs in [('actual_uniform',actual),('B1_uniform',nulls)] for m in refs]
    for cell, refs in [('actual_A5',actual_a5),('B1_A5',planned)]:
        cells += [dict(j, cell=cell, checkpoint=str(Path(j['directory'])/'checkpoint.pt'),
                       native_items=str(study.OUTPUT/'A/evaluation'/j['id']/'native/items.csv.gz')) for j in refs]
    c.verify_sources(sources)
    record = dict(jobs=planned, cells=cells, sources=sources, prior=prior, maximum_new_fits=12,
                  entropy_absolute_shift_bits=.1, absolute_brier_effect=.001, seeds=[0,1,2,3], matrix_draws=[0,1,2],
                  frozen_before_A5_training=True, conditional=True, other_crosses=[],
                  estimated_disk_bytes=12*max(j['forecast_disk_bytes'] for j in cm['jobs'] if not j['reuse']))
    io.freeze(path, record); return record


def selection_gate(a5_entropy, uniform_entropy, table):
    mask = (table.environment.eq('v6') & table.policy.eq('A5_cross_category') &
            table.evaluation_distribution.eq('common_uniform') & table.target_prior.eq('evaluation_distribution_prior') &
            table.a.eq('native') & table.b.eq('uniform_native') & table.metric.eq('excess_brier'))
    rows = table[mask]
    if len(rows)>1:raise ValueError('Duplicate prespecified gate rows')
    shift = float(a5_entropy-uniform_entropy); passed = False; evidence = {}
    if len(rows):
        r = rows.iloc[0]; evidence = r.to_dict()
        passed = (np.isfinite([r.difference,r.ci_low,r.ci_high]).all() and abs(r.difference)>=.001 and
                  (r.ci_low>0 or r.ci_high<0) and r.ci_low<=r.ci_high and
                  r.model_seeds==r.expected_models==r.available_models==4 and r.valid_bootstrap_draws>0 and r.undefined_observations==0)
    return dict(triggered=bool(np.isfinite(shift) and abs(shift)>=.1 and passed), entropy_shift_bits=shift,
                computational_row=evidence, selection_uses_human_outcomes=False)


def decision(record):
    output, _ = locations(); path = output/'decision.json'
    if path.exists():
        result = study.read(path); c.verify_sources(result['sources']); return result
    status = study.OUTPUT/'workstreams/A/status.json'
    if not status.exists() or not study.read(status).get('complete'):return dict(status='awaiting_A', triggered=False)
    for m in record['cells']:
        if m['cell']=='actual_A5' and not stats._completed(study.OUTPUT/'A/evaluation'/m['id']):
            raise ValueError('All four completed A5 evaluations required before gate decision')
    table = study.REPORT/'A/paired_computational_intervals.csv'
    provenance = study.REPORT/'A/sampling_statistics_provenance.json'
    if not provenance.exists() or study.read(provenance)['status']!='complete':stats.run()
    evidence = study.read(provenance); c.verify_sources(evidence['sources'])
    paths = [study.OUTPUT/'A/analytical/v6'/policy/'summary.json' for policy in ['A5_cross_category','A0_uniform']]
    for p in paths:
        if not stats._completed(p.parent):raise ValueError('Completed exact-prior summaries required')
    result = selection_gate(*(study.read(p)['posterior_entropy_bits'] for p in paths), pd.read_csv(table))
    result['sources'] = {str(p):io.sha(p) for p in paths+[table,provenance]}
    io.freeze(path,result); return result


def require_training_gates():
    study.verify()
    for name in ['preflight.json','profile_gate.json']:
        if not study.read(study.OUTPUT/name).get('passed'):raise ValueError('Passed common training gate required')
    for name in 'ABCDE':
        if not study.read(study.OUTPUT/'workstreams'/name/'status.json').get('complete'):
            raise ValueError('A-E must finish before the conditional cross')


def profile(record):
    output, _ = locations(); path = output/'profile.json'
    if not path.exists():
        job = next((j for j in record['jobs'] if not list(Path(j['directory']).glob('epoch_*/training_state.pt'))), None)
        if job is None:raise ValueError('No fresh prefix available for measured profiling')
        wall, cpu = time.monotonic(), time.process_time(); a.fit(job,epochs=2)
        state = Path(job['directory'])/'epoch_0002/training_state.pt'; a.verify_prior_binding(job,state)
        io.freeze(path,dict(id=job['id'],seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu,
                            sources={str(p):io.sha(p) for p in [state,state.parent/'sampling_binding.json']}))
    result = study.read(path); c.verify_sources(result['sources']); used = study.budget(); limits = study.config()['resource_limits']
    if (used['cpu_seconds']+max(result['cpu_seconds'],result['seconds'])/2*400*12*2 > limits['cpu_hours']*3600 or
        used['disk_bytes']+record['estimated_disk_bytes']>limits['disk_bytes']):raise ValueError('Conditional cross exceeds remaining shared budget')


def common_bank(matrix, count):
    s, _, _ = a.sample_episodes(matrix.values,np.ones(matrix.shape[1])/matrix.shape[1],count,202612114)
    return s, a.posterior_batch(matrix.values,s,np.ones(matrix.shape[1])/matrix.shape[1])@matrix.values.T


def saved_bank(matrix, count):
    from iscci_validation.dataio import matrix_sha256
    output, _ = locations(); output.mkdir(parents=True,exist_ok=True)
    path, metadata = output/'common_bank.npz', output/'common_bank.json'
    identity = dict(matrix_sha256=matrix_sha256(matrix),objects=list(map(str,matrix.index)),
                    features=list(map(str,matrix.columns)),episodes=count,seed=202612114)
    if not path.exists():
        support, truth = common_bank(matrix,count)
        np.savez_compressed(path,support=support,truth=truth)
        io.freeze(metadata,dict(identity=identity,sources={str(path):io.sha(path)}))
    frozen = study.read(metadata)
    if frozen['identity']!=identity:raise ValueError('Common bank identity changed')
    c.verify_sources(frozen['sources'])
    with np.load(path) as bank:return bank['support'].copy(),bank['truth'].copy()


def contrast(frame, metric, draws):
    units = {k:[(d,s) for d in ([-1] if k.startswith('actual') else range(3)) for s in range(4)] for k in COEFFICIENTS}
    return stats._behavior_contrast(frame,COEFFICIENTS,units,max(1,frame.item_id.nunique()),metric,draws)


def _validated_cell_model(cell, record):
    """A.fit saves raw int64 CSV bytes; historical uniform fits used int8."""
    if cell['cell'] not in ['actual_A5','B1_A5']:return c._validated_model(cell)
    from iscci_validation.dataio import matrix_sha256
    from iscci_validation.training import load_trained_model
    from .transfer_embeddings import SETTINGS
    model, meta = load_trained_model(Path(cell['checkpoint']))
    matrix = pd.read_csv(cell['matrix'],index_col=0)
    if (matrix.values.dtype!=np.dtype('int64') or not np.isin(matrix.values,[0,1]).all() or
        meta['object_names']!=matrix.index.tolist() or meta['task_names']!=matrix.columns.tolist() or
        meta['matrix_sha256']!=matrix_sha256(matrix) or meta['seed']!=cell['seed'] or meta['epoch']!=400 or
        meta['condition']!=cell['id'] or meta['training_parameters']!=SETTINGS or
        meta.get('provenance',{}).get('prior_sha256')!=record['prior']['prior_sha256']):
        raise ValueError('A5 int64 checkpoint matrix/identities/prior/native schedule mismatch')
    reference = next(m for m in record['cells'] if m['cell']=='actual_uniform' and m['seed']==cell['seed'])
    original, original_matrix = c._validated_model(reference)
    if (not matrix.index.equals(original_matrix.index) or not matrix.columns.equals(original_matrix.columns) or
        not torch.equal(model.input_to_independent.weight,original.input_to_independent.weight)):
        raise ValueError('A5 frozen embedding differs from original V6 reference')
    model.input_to_independent.weight.requires_grad_(False)
    return model.eval(), matrix


def analyze(record):
    from .hybrid_improvements_readouts import probabilities
    from .environment_interactions_controls import outcome_inventory
    output, report = locations(); base = pd.read_csv(record['prior']['matrix'],index_col=0)
    support, truth = saved_bank(base,study.config()['readout_test_episodes']); behavior, computational, sources = [], [], {}
    for m in record['cells']:
        folder = output/'scoring'/f"{m['cell']}_{m['draw']}_{m['seed']}"
        if not study.done(folder):
            model, matrix = _validated_cell_model(m,record); validate_inventory(base,matrix,np.load(record['prior']['prior']))
            item_path = Path(m['native_items']); marker = item_path.parent/'complete.json'
            if not stats._completed(item_path.parent):raise ValueError('Completed native item source required: '+str(item_path))
            items = stats._read_items(item_path); _, _, q = probabilities(model,support,matrix.values)
            metrics, audit = query_diagnostics(q,truth,support)
            for f in [items,metrics]:f['family']=m['cell']; f['draw']=m['draw']; f['seed']=m['seed']
            metrics.to_csv(folder/'query.csv',index=False); items.to_csv(folder/'items.csv.gz',index=False)
            io.freeze(folder/'inputs.json',dict(sources={str(p):io.sha(p) for p in [item_path,marker,Path(m['checkpoint']),output/'common_bank.npz',output/'common_bank.json']},audit=audit))
            study.finish(folder)
        c.verify_sources(study.read(folder/'inputs.json')['sources']); sources[str(folder/'complete.json')]=io.sha(folder/'complete.json')
        behavior.append(pd.read_csv(folder/'items.csv.gz',dtype={'item_id':str,'cluster_id':str})); metrics = pd.read_csv(folder/'query.csv')
        for metric in ['excess_brier','excess_logloss']:
            values = metrics.assign(item_id=metrics.episode.astype(str),cluster_id=metrics.episode.astype(str),
                                    human=0.,paper_selected=True,task='computational',dataset=metric,prediction=metrics[metric])
            computational.append(values)
        study.budget()
    rows = []; draws = study.config()['bootstrap_draws']; behavior = pd.concat(behavior,ignore_index=True)
    for (task,dataset), original in outcome_inventory().groupby(['task','dataset'],observed=True):
        part = stats._canonical_metadata(behavior[behavior.task.eq(task)&behavior.dataset.eq(dataset)],original)
        for metric in ['paper_statistic','pearson_r']:
            r = contrast(part,metric,draws); r['shared_coverage']=r['shared_items']/len(original)
            rows.append(dict(outcome='behavioral',task=task,dataset=dataset,metric=metric,**r))
    for dataset, part in pd.concat(computational,ignore_index=True).groupby('dataset'):
        rows.append(dict(outcome='computational',task='computational',dataset=dataset,metric='mean_prediction',**contrast(part,'mean_prediction',draws)))
    table = correct_families(pd.DataFrame(rows),['outcome','metric']); table.to_csv(report/'interaction_estimates.csv',index=False)
    (report/'RESULTS.md').write_text('# Conditional Environment x Sampling\n\n(B1_A5-B1_uniform)-(actual_A5-actual_uniform). Common actual-V6 uniform computational bank.\n\n'+table[['outcome','task','dataset','metric','difference','ci_low','ci_high','shared_items','status']].to_markdown(index=False))
    io.freeze(output/'analysis_sources.json',dict(sources=sources))


def run(allow_training=False):
    """Parent invokes after A-E. Default may decide, but cannot launch fits."""
    try:
        record = prepare(); output, report = locations()
        gate = decision(record)
        if (output/'complete.json').exists() and study.done(output):
            if (output/'analysis_sources.json').exists():
                for marker in study.read(output/'analysis_sources.json')['sources']:
                    leaf = Path(marker).parent
                    if not stats._completed(leaf):raise ValueError('Cached scoring leaf incomplete')
                    c.verify_sources(study.read(leaf/'inputs.json')['sources'])
            return study.read(report/'status.json')
        status = gate.get('status','not_triggered' if not gate['triggered'] else 'triggered_pending_fits')
        if gate['triggered'] and allow_training:
            require_training_gates(); profile(record)
            for job in record['jobs']:
                c.verify_sources(record['sources']); a.fit(job); a.evaluate(job)
            analyze(record); status = 'evaluated'
        result = dict(status=status,triggered=gate['triggered'],maximum_new_fits=12,training_launched=status=='evaluated')
        io.atomic_json(report/'status.json',result)
        if status=='evaluated':study.finish(output,extra_files=[report/'status.json',report/'interaction_estimates.csv',report/'RESULTS.md'])
        if status=='not_triggered':
            (report/'RESULTS.md').write_text('# Conditional Environment x Sampling\n\nNot triggered by the prespecified nonhuman gate. No new fits or behavioral effects.\n')
            study.finish(output,extra_files=[report/'status.json',report/'RESULTS.md'])
        return result
    finally:study.budget()
