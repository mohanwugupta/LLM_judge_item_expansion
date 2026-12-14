"""Completion-gated, source-backed mechanistic reports; undefined is not zero."""
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study

DOCUMENTS = ['EXPERIMENT_A_SEMANTIC_LEARNING_MECHANISMS.md', 'EXPERIMENT_B_INFORMATION_QUALITY_INTERACTION.md',
    'EXPERIMENT_C_NONMONOTONICITY_MECHANISMS.md', 'EXPERIMENT_D_INTEGRATED_MECHANISTIC_TEST.md',
    'EXPERIMENT_E_NOVEL_BEHAVIORAL_PREDICTIONS.md', 'DECODER_CONVERGENCE_AUDIT.md',
    'EXPERIMENT_COVERAGE_MANIFEST.md', 'SUPPORTED_AND_UNSUPPORTED_HYPOTHESES.md',
    'THEORETICAL_SYNTHESIS.md', 'REMAINING_UNCERTAINTIES.md']


def evidence_status(table):
    if table.empty:
        return 'untested_or_not_triggered'
    finite = np.isfinite(table[['difference', 'ci_low', 'ci_high', 'holm_p']]).all(axis=1)
    supported = finite & table.holm_p.lt(.05) & ((table.ci_low > 0) | (table.ci_high < 0))
    return 'supported_under_tested_conditions' if supported.any() else 'inconclusive'


def save_figure(directory, number, title, frame, value='difference', label='condition', x=None, series=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    prefix = directory/f'figure_{number:02d}'; source = directory/f'figure_{number:02d}_source.csv'
    frame.to_csv(source, index=False)
    finite = frame[np.isfinite(pd.to_numeric(frame[value], errors='coerce'))].copy() if value in frame else pd.DataFrame()
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained'); ax.set_title(title, loc='left', fontsize=13)
    if finite.empty:
        status = '; '.join(map(str, frame['status'].unique())) if 'status' in frame else 'No defined registered result'
        ax.text(.5, .5, status.replace('_', ' '), transform=ax.transAxes, ha='center', va='center', wrap=True)
        ax.set_axis_off()
    elif x is not None:
        if series:
            for name, group in finite.groupby(series, sort=True):
                group = group.sort_values(x); ax.plot(group[x], group[value], marker='o', markersize=3, label=str(name))
            ax.legend(fontsize=7, ncol=2, loc='best')
        else:
            ax.scatter(finite[x], finite[value], s=25)
            lo = min(finite[x].min(), finite[value].min()); hi = max(finite[x].max(), finite[value].max())
            ax.plot([lo, hi], [lo, hi], color='#777777', linestyle='--', linewidth=1)
        ax.set_xlabel(x.replace('_', ' ')); ax.set_ylabel(value.replace('_', ' '))
    else:
        labels = finite[label].astype(str) if label in finite else finite.index.astype(str)
        indices = np.arange(len(finite)); ax.scatter(finite[value], indices, s=23, color='#177E89')
        if {'ci_low', 'ci_high'} <= set(finite):
            for i, (_, row) in enumerate(finite.iterrows()):
                if np.isfinite([row.ci_low, row.ci_high]).all():
                    ax.plot([row.ci_low, row.ci_high], [i, i], color='#177E89', linewidth=1)
        ax.set_yticks(indices, labels, fontsize=7); ax.axvline(0, color='#999999', linewidth=.7)
        ax.set_xlabel(value.replace('_', ' ')); ax.invert_yaxis()
        if len(finite) > 40:
            fig.set_size_inches(11, min(22, .22*len(finite)+2))
    for suffix in ['.png', '.pdf']:
        fig.savefig(prefix.with_suffix(suffix), dpi=150, metadata={'CreationDate': None, 'ModDate': None} if suffix == '.pdf' else None)
    plt.close(fig)
    with Image.open(prefix.with_suffix('.png')) as image:
        nonblank = bool(np.array(image.convert('RGB')).std() > 1)
    files = [prefix.with_suffix('.png'), prefix.with_suffix('.pdf'), source]
    return dict(number=number, title=title, numeric_points=len(finite), source_rows=len(frame),
                nonblank=nonblank, files={str(p): io.sha(p) for p in files})


def read_table(relative, required=True):
    path = study.REPORT/relative
    if not path.exists():
        if required:
            raise ValueError('Required completed report table missing: '+str(path))
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _table(frame, limit=50):
    if frame.empty:
        return 'No registered defined result; inspect the coverage/status records.'
    return frame.head(limit).to_markdown(index=False, floatfmt='.5g')+(
        f'\n\nShowing {limit}/{len(frame)} rows; complete machine-readable source accompanies this report.' if len(frame) > limit else '')


def _labels(frame, columns):
    result = frame.copy()
    result['label'] = result[columns].astype(str).agg(' / '.join, axis=1) if len(result) else pd.Series(dtype=str)
    return result


def convergence_audit():
    rows = []
    for path in (study.OUTPUT/'A').rglob('fits.json'):
        record = study.read(path)
        for row in record['fits']:
            rows.append(dict(path=str(path), **{k: v for k, v in row.items() if k != 'starts'},
                             starts=len(row.get('starts', []))))
    table = pd.DataFrame(rows); table.to_csv(study.REPORT/'A/decoder_convergence.csv.gz', index=False)
    if table.empty:
        raise ValueError('No new probe convergence records')
    return table.groupby(['family', 'role']).agg(fits=('converged', 'size'),
        stationary_fraction=('converged', 'mean'), maximum_gradient=('gradient_norm', 'max')).reset_index()


def _ledger(a, b, c, d):
    rows = [
        ('1.1', 'Which semantic statistics differ across sources?', 'partially_resolved', 'computational_foundations_20261210_v1', 'Descriptive statistics and geometry do not identify unique behaviorally causal dimensions.'),
        ('1.2', 'What context experience does the actual sampler generate?', 'supported_operational_characterization', 'computational_foundations_20261210_v1/completion_v1', 'Actual sampler is not the literal manuscript protocol.'),
        ('1.3', 'Does semantic organization matter beyond marginals?', 'partially_resolved', 'causal_environments_20261210_v1', 'Do not attribute effects to a unique hierarchy level without valid matched manipulations.'),
        ('1.4', 'Are cross-category bridges causally necessary?', 'blocked_by_experimental_feasibility', 'environment_computation_interactions_v1/D', 'Zero of six registered primary candidates passed the validity gates; no neural test.'),
        ('1.5', 'Which features are useful contexts?', 'untested', 'mega_prd.md', 'No new context-inventory optimization authorized.'),
        ('1.6', 'Does differential context sampling alter cognition?', 'partially_resolved', 'environment_computation_interactions_v1/A', 'Learning exposure and experienced prior are not uniquely separated.'),
        ('2.1', 'Which learning objectives change feature accessibility?', evidence_status(a), 'A/paired_accessibility.csv', 'Stationary probes are not proofs of globally accessible or absent information.'),
        ('2.2', 'Does bypassing ISC help contextual inference?', 'partially_resolved', 'computational_foundations_20261210_v1', 'Statistical representations change encoding objectives and input provenance.'),
        ('2.3', 'Does exact sampler inference explain human judgments?', 'partially_resolved', 'C/item_decompositions.csv.gz', 'Exact optimality is defined only under the operational one/two-support sampler.'),
        ('2.4', 'What limits native padded mean pooling?', 'partially_resolved', 'hybrid_improvements_20261210_v1', 'No new pooling architecture or padding intervention in this study.'),
        ('2.5', 'Does input quality determine application effectiveness?', evidence_status(b), 'B/paired_interactions.csv', 'Noise families match marginal balanced error imperfectly; M5 is privileged.'),
        ('2.5C', 'Do hidden states add accessible information beyond label probabilities?', evidence_status(c), 'C/hidden_versus_label.csv', 'Theoretical injectivity and finite-precision conditioning qualify readout comparisons.'),
        ('2.6', 'Do semantic interventions have predicted downstream consequences?', evidence_status(d), 'D/predicted_versus_observed.csv', 'Prospective response transfer is not causal mediation; no adoption from aggregate fit.'),
        ('3.1', 'Which prospective stimuli distinguish competing accounts?', 'predictions_generated_not_behaviorally_validated', 'E/prospective_predictions.csv.gz', 'No new responses collected; independent behavioral validation remains necessary.')]
    return pd.DataFrame(rows, columns=['experiment', 'question', 'status', 'evidence', 'remaining_uncertainty'])


def reports():
    from .mechanistic_pipeline import require_workstreams
    require_workstreams(); folder = study.OUTPUT/'reporting'
    if study.done(folder):
        return
    study.verify()
    a = read_table('A/paired_accessibility.csv'); b = read_table('B/paired_interactions.csv')
    c = read_table('C/hidden_versus_label.csv'); decomp = read_table('C/item_decompositions.csv.gz')
    d = read_table('D/representation_application_interactions.csv', False)
    prediction = read_table('D/predicted_versus_observed.csv', False)
    behavior = read_table('behavior/paired_contrasts.csv'); coverage = read_table('behavior/coverage.csv')
    trajectory = read_table('A/learning_trajectories.csv'); response = read_table('B/response_functions.csv')
    decoder = convergence_audit(); ledger = _ledger(a, b, c, d)
    ledger.to_csv(study.REPORT/'research_question_ledger.csv', index=False)
    prospective = pd.read_csv(study.OUTPUT/'E/prospective_predictions.csv.gz')
    prospective.to_csv(study.REPORT/'prospective_predictions.csv.gz', index=False)
    allocation = pd.concat([pd.read_csv(p).assign(label=p.parent.name) for p in (study.OUTPUT/'A/native_objective_audit').glob('*/allocation.csv')])
    allocation = allocation.groupby(['task_id', 'auxiliary']).effective_task_mass.mean().reset_index()
    allocation['label'] = allocation.task_id.astype(str)+' / '+np.where(allocation.auxiliary, 'auxiliary', 'semantic')
    figures = []; directory = study.REPORT/'figures'
    figures.append(save_figure(directory, 1, 'ISC objective: exact mean task-example allocation', allocation, 'effective_task_mass', 'label'))
    for number, scope, title in [(2, 'full', 'Accessibility after learning-objective interventions'), (3, 'heldout', 'Target-excluded recovery with matched permitted information')]:
        part = a[a.scope.eq(scope) & a['mode'].eq('oof') & a.decoder.isin(['nonlinear', 'nonlinear32']) & a.metric.eq('balanced_brier')]
        figures.append(save_figure(directory, number, title, _labels(part, ['environment', 'condition', 'decoder']), label='label'))
    mean = trajectory.groupby(['environment', 'condition', 'epoch']).object_disjoint_balanced_brier.mean().reset_index()
    mean = _labels(mean, ['environment', 'condition'])
    figures.append(save_figure(directory, 4, 'Object-disjoint linear accessibility over existing training snapshots', mean, 'object_disjoint_balanced_brier', x='epoch', series='label'))
    primary = response[response.posterior.eq('learned') & response.regime.eq('adaptation') & response.passes.eq(80) & response.scope.eq('heldout_query') & response.family.isin(['N0', 'N3']) & response.mechanism.isin(['M1', 'M3'])].copy()
    from .mechanistic_noise import _environment
    primary['target_balanced_error'] = [0. if r.family == 'N0' else _environment(r.environment)['levels'][int(r.level)] for r in primary.itertuples()]
    figures.append(save_figure(directory, 5, 'Information quality by inference mechanism; fixed context source', _labels(primary, ['environment', 'mechanism']), 'excess_brier', x='target_balanced_error', series='label'))
    selection = b[b.posterior.eq('learned') & b.regime.eq('adaptation') & b.passes.eq(80) & b.scope.eq('heldout_query') & b.metric.eq('excess_brier') & b.contrast.eq('noise_minus_zero_gap') & b.a.eq('M3') & b.b.eq('M1') & b.level.eq(1)]
    figures.append(save_figure(directory, 6, 'Intermediate error structure: change in learned-minus-analytic loss gap', _labels(selection, ['environment', 'family']), label='label'))
    selection = b[b.posterior.eq('learned') & b.regime.eq('adaptation') & b.passes.eq(80) & b.scope.eq('heldout_query') & b.metric.eq('excess_brier') & b.contrast.eq('mechanism_gap') & b.a.eq('M3') & b.b.eq('M4') & b.level.eq(1)]
    figures.append(save_figure(directory, 7, 'Learned application versus training-estimated analytical correction', _labels(selection, ['environment', 'family']), label='label'))
    mean = decomp.groupby('environment')[['native_delta', 'analytic_delta', 'residual_delta']].mean().reset_index()
    melted = mean.melt(id_vars='environment', var_name='component', value_name='difference')
    figures.append(save_figure(directory, 8, 'Native extension effect = mathematical effect + application residual', _labels(melted, ['environment', 'component']), label='label'))
    figures.append(save_figure(directory, 9, 'Native and mathematical extension effects on original human items', decomp.groupby(['environment', 'item_id'])[['analytic_delta', 'native_delta']].mean().reset_index(), 'native_delta', x='analytic_delta'))
    status = study.read(study.OUTPUT/'D/manifest.json')['status']
    if d.empty:
        d = pd.DataFrame(dict(status=[status])); prediction = pd.DataFrame(dict(status=[status]))
    else:
        d = d[d.scope.eq('heldout_query') & d.metric.eq('excess_brier')]
    figures.append(save_figure(directory, 10, 'Integrated representation by application interaction', _labels(d, ['environment', 'condition']) if 'condition' in d else d, label='label'))
    figures.append(save_figure(directory, 11, 'Frozen response-function predictions versus observed new-encoder gaps', prediction, 'difference', x='predicted_learned_minus_analytic'))
    p = pd.read_csv(study.OUTPUT/'C/prospective/prediction_bank.csv.gz')
    p = p.sort_values('mechanism_difference', key=abs, ascending=False).groupby(['environment', 'direction'], sort=False).head(3)
    p['label'] = p.premise+' + '+p.additional_premise+' -> '+p.conclusion
    figures.append(save_figure(directory, 12, 'Prospective diagnostic stimuli: native-minus-mathematical extension effects', p, 'mechanism_difference', 'label'))
    if len(figures) != 12 or not all(f['nonblank'] for f in figures):
        raise ValueError('Twelve verified nonblank source-backed figures required')
    io.freeze(study.REPORT/'figure_manifest.json', figures)
    caveats = ('The 64-dimensional ISC40 / CI400 schedules, native padding, original human stimuli and scorers are preserved. '
        'Human outcomes never select conditions or optimization settings. Seeds are not environmental replications. '
        'Undefined outcomes remain undefined. Hidden coordinates are never aligned across independent models. '
        'A failed probe does not establish absent information. No causal mediation percentage or architecture adoption is inferred.\n')
    main_a = a[a['mode'].eq('oof') & a.scope.eq('heldout') & a.metric.eq('balanced_brier')]
    documents = {}
    documents[DOCUMENTS[0]] = '# Semantic Learning Mechanisms\n\n'+caveats+'\n## Paired Target-Excluded Effects\n\n'+_table(main_a)+'\n\nPositive loss differences favor native ISC. See A/reconstruction.csv.gz for known-object, full-information, task/prevalence annotations and feature-level results. R3 jointly changes conditioning, architecture and target weighting; R3w isolates the native expected target weighting in that joint architecture. R4 also removes nonlinear task/item interactions.\n'
    documents[DOCUMENTS[1]] = '# Information Quality And Application\n\n'+caveats+'\nThe estimand is learned-minus-analytic loss, and its change from zero error. Positive favors mathematical application. Training and evaluation corruption draws are independently crossed, not flattened. M0 is an unmanipulated anchor; M5 has privileged process knowledge. N5/N6 corrections are marginal and not joint Bayes optima.\n\n'+_table(b[b.metric.eq('excess_brier') & b.contrast.eq('noise_minus_zero_gap') & b.a.eq('M3') & b.b.eq('M1')])+'\n\nSee response_functions.csv, sensitivity and transfer evaluations, independent held-out queries, and crossover_diagnostics.json. No crossover is forced.\n'
    head = read_table('C/finite_precision_audit.csv')
    documents[DOCUMENTS[2]] = '# Nonmonotonicity Mechanisms\n\n'+caveats+'\nAll 52 shared original items (of 80 total) are retained. Argument 2 is not synonymous with the extended argument: strict set inclusion establishes identity. Native = mathematical + residual is an algebraic decomposition, not causal mediation. The majority baseline is descriptive, not evidence of nonmonotonic computation.\n\n'+_table(read_table('C/per_seed_summary.csv'))+'\n\n## Hidden Versus Label Readout\n\n'+_table(c)+'\n\n## Actual Float32 Label-Head Recovery\n\n'+_table(head)+'\n\nThe centered label heads may be theoretically injective; finite precision, conditioning, parameter count and readout accessibility remain distinct from information erasure. Larger support sets are OOD for the exact operational sampler.\n'
    documents[DOCUMENTS[3]] = '# Integrated Mechanistic Test\n\nStatus: '+status+'.\n\n'+caveats+'\nCommon-posterior application tests precede separate native end-to-end CI400. Actual all-context ridge reconstruction quality, not eight-target probe performance, determines frozen response-function predictions. Predictions outside the measured B domain are undefined rather than extrapolated.\n\n'+_table(d)+'\n\n## Predicted Versus Observed\n\n'+_table(prediction)+'\n'
    documents[DOCUMENTS[4]] = '# Novel Behavioral Predictions\n\nNo new human or LLM responses were collected. The frozen E bank supplies competing accounts, manipulations, model-specific magnitudes, semantic statistics, seed robustness, confounds, measures and falsification criteria. These are predictions, not validated human effects. Original human nonmonotonicity stimuli were excluded. Unstable candidates never fill an unmet balance quota.\n\n'+_table(prospective)+'\n'
    old = read_table('A/previous_decoder_convergence.csv.gz')
    documents[DOCUMENTS[5]] = '# Decoder Convergence Audit\n\nPrevious recorded fits: '+str(len(old))+'. New probes use closed-form ridge or float64 L-BFGS-B with fixed penalties and two training-objective-selected nonlinear starts. First-order stationarity <=1e-4 does not establish global optimality. Hyperparameters and preprocessing use training objects only.\n\n'+_table(decoder)+'\n'
    reconciliation = read_table('previous_coverage_reconciliation.csv')
    documents[DOCUMENTS[6]] = '# Experiment Coverage\n\nFit completion and scientific contrast coverage are different. The previous 32 unavailable contrast/metric combinations are retained individually below: 20 computational combinations are deferred and 12 context-behavior combinations unavailable. None is silently marked repaired or interpreted as zero effect.\n\n'+_table(reconciliation, 40)+'\n\n## New Human Outcome Coverage\n\n'+_table(coverage.groupby(['task', 'dataset']).agg(evaluations=('items', 'size'), minimum_defined=('defined', 'min')).reset_index())+'\n'
    documents[DOCUMENTS[7]] = '# Supported And Unsupported Hypotheses\n\n'+_table(ledger)+'\n\nNonsignificance is not equivalence. Statuses summarize operational tests, not unique causal explanations. Read the linked contrasts and uncertainty before generalizing.\n'
    documents[DOCUMENTS[8]] = '# Theoretical Synthesis\n\n'+caveats+'\n## Semantic Knowledge\nStatistical organization constrains the operational context space; the prior cross-category manipulation failed feasibility and therefore does not test bridge necessity.\n\n## Semantic Learning\n'+evidence_status(main_a)+'. Interpret named objective interventions through their actual changed supervision and nonlinearities. Adequately optimized probes can distinguish accessibility under a decoder from absent information.\n\n## Information Quality\n'+evidence_status(b)+'. Independently manipulated observation errors isolate information supplied to application while leaving the generating environment and context network intact. Corrections test whether learned compensation exceeds explainable reliability calibration.\n\n## Native Contextual Computation\n'+evidence_status(c)+'. Native-minus-mathematical residuals localize a computational difference; full-rank context-label heads preclude assuming information erasure from a compact-readout disadvantage alone.\n\n## Integrated Account\n'+status+'. New-encoder predictions are frozen from nonhuman response functions. Their agreement or disagreement tests generalization, not mediation. No architecture is automatically adopted.\n\n## Prospective Tests\nThe prediction bank is frozen and unvalidated. Independent responses are needed to distinguish the computational accounts.\n'
    documents[DOCUMENTS[9]] = '# Remaining Uncertainties\n\n'+_table(ledger[['experiment', 'status', 'remaining_uncertainty']])+'\n\nFour network seeds do not provide independent semantic environments. Original-human/NOVA replications, feature partitions, train/test corruption draws and human item clusters address distinct uncertainty sources. A one-hot encoder learns known objects; held-out queries do not establish unseen-concept encoding. Errors matched on balanced Brier can differ in covariance and informativeness. Readout rank, parameter count, optimization, representational conditioning and finite precision remain relevant alternatives. The original benchmark has limited item coverage and a strong majority-response imbalance.\n'
    for name, content in documents.items():
        path = study.REPORT/name
        if path.exists() and path.read_text() != content:
            raise ValueError('Refusing to replace an existing scientific report: '+str(path))
        if not path.exists():
            path.write_text(content)
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Mechanistic Foundations</title>',
            '<style>body{font:16px system-ui;max-width:1120px;margin:32px auto;padding:0 20px;color:#242424}img{max-width:100%}pre{white-space:pre-wrap}section{border-top:1px solid #ccc;padding:20px 0}</style>', '<h1>Mechanistic Foundations of ISC-CI</h1>']
    for name, content in documents.items():
        html.append('<section><a href="'+escape(name)+'">'+escape(name)+'</a><pre>'+escape(content)+'</pre></section>')
    for figure in figures:
        html.append('<figure><img src="figures/figure_'+f"{figure['number']:02d}"+'.png" alt="'+escape(figure['title'])+'"><figcaption>'+escape(figure['title'])+'</figcaption></figure>')
    html.append('</html>'); (study.REPORT/'index.html').write_text('\n'.join(html))
    study.finish(folder, extra_files=[p for p in study.REPORT.rglob('*') if p.is_file()], reports=10, figures=12,
                 all_figures_have_source_tables=True, no_new_responses=True)
