"""Original scoring on frozen common and per-model maximum-coverage trials."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform

from leuven_expansion import stage1_collection as io
from . import unified_expansion as study


def subset_tasks(tasks, names):
    return {task: data.loc[[study.previous.eligibility(row, names)[0] for row in data.to_dict('records')]].copy()
        for task, data in tasks.items()}


def paired_conditions(names):
    available = set(names); pairs = []
    for minimum in [4, 1]:
        for domain in ['restricted228', 'expanded277']:
            sources = ['human277', 'v5277', 'v6277', 'random277', 'nova277']
            for a, b in [('human277', s) for s in sources[1:]]+[('v5277', 'v6277'), ('v6277', 'random277'), ('v6277', 'nova277')]:
                pairs.append((f'{a}_{domain}_min{minimum}', f'{b}_{domain}_min{minimum}'))
        for source, restricted, expanded in [('human350', 'restricted293', 'expanded350'), ('v6350', 'restricted293', 'expanded350')]+[
                (s, 'restricted228', 'expanded277') for s in ['human277', 'v5277', 'v6277', 'random277', 'nova277']]:
            pairs += [(f'{source}_{restricted}_min{minimum}', f'{source}_{expanded}_min{minimum}'),
                (f'{source}_{restricted}_min{minimum}', f'{source}_{expanded}_locked_to_{restricted}_min{minimum}')]
        pairs += [(f'nova277_restricted228_min{minimum}', f'nova787_restricted228_min{minimum}'),
            (f'nova277_expanded277_min{minimum}', f'nova787_intersection277_min{minimum}'),
            (f'nova277_restricted228_min{minimum}', f'nova787_matched_vocab_restricted228_min{minimum}'),
            (f'nova277_expanded277_min{minimum}', f'nova787_matched_vocab_intersection277_min{minimum}'),
            (f'nova787_restricted228_min{minimum}', f'nova787_expanded787_min{minimum}'),
            (f'nova787_intersection277_min{minimum}', f'nova787_expanded787_min{minimum}'),
            (f'nova787_restricted228_min{minimum}', f'nova787_verified_aux_restricted228_min{minimum}'),
            (f'human350_restricted293_min{minimum}', f'historical_human_min{minimum}')]
    for name in names:
        if name.endswith('_min4'): pairs.append((name, name[:-1]+'1'))
    return list(dict.fromkeys(pair for pair in pairs if set(pair) <= available))


def prepare(record):
    from iscci_validation.behavior import load_tasks, item_table
    output, report = study.locations(); destination = output/'evaluation_plan'
    if (destination/'manifest.json').exists():
        study.previous.followup.complete(destination); return
    destination.mkdir(exist_ok=True)
    tasks = load_tasks(study.previous.previous.UPSTREAM/'data')
    common = pd.read_csv(output/'objects/restricted228.csv').current_object.tolist()
    settings = json.loads((study.ROOT/'configs/v4_human_behavior_validation.json').read_text())
    names_by_scope = {'common': common}
    for c in record['contexts']: names_by_scope['max_'+c['condition']] = c['object_names']
    if any(not set(common) <= set(names) for names in names_by_scope.values()):
        raise ValueError('Common trial objects are not present in every registered model')
    rows = []; distributions = []; exclusions = []
    for scope, names in names_by_scope.items():
        folder = destination/scope; folder.mkdir(exist_ok=True)
        for task, data in tasks.items():
            items = item_table(task, data)[0]
            eligible = [study.previous.eligibility(row, names) for row in items.to_dict('records')]
            keep = np.array([a for a, _ in eligible], bool)
            for item, (_, missing) in zip(items.to_dict('records'), eligible):
                if missing: exclusions.append(dict(scope=scope, task=task, dataset=item['dataset'], item_id=item['item_id'], missing_objects=json.dumps(missing)))
            for dataset, group in items.assign(eligible=keep).groupby('dataset', dropna=False):
                rows.append(dict(scope=scope, task=task, dataset=dataset, original_items=len(group),
                    retained=int(group.eligible.sum()), excluded=int((~group.eligible).sum())))
                for retained, part in group.groupby('eligible'):
                    values = part.human.dropna()
                    distributions.append(dict(scope=scope, task=task, dataset=dataset, retained=bool(retained), items=len(part),
                        human_mean=float(values.mean()), human_sd=float(values.std()), human_median=float(values.median())))
            subset_tasks({task: data}, names)[task].to_csv(folder/f'{task}_trials.csv', index=False)
    pd.DataFrame(rows).to_csv(destination/'coverage.csv', index=False)
    pd.DataFrame(distributions).to_csv(destination/'human_distributions.csv', index=False)
    pd.DataFrame(exclusions).to_csv(destination/'identity_exclusions.csv.gz', index=False)
    conditions = [c['condition'] for c in record['contexts']]+['historical_human_min4', 'historical_human_min1', 'released', 'original_reconstructed']
    io.freeze(destination/'protocol.json', dict(common_names=common, settings=settings, pairs=paired_conditions(conditions),
        bootstrap_repetitions=2000, seed=study.config()['analysis_seed'], identity_policy='Existing verified mappings only; no novel aliases from behavioral results',
        common_item_primary=True, maximum_coverage_not_paired=True, no_human_outcome_selection=True,
        nova_triplets='Published matrix repository lacks the reported1424 selected human triplets; do not reconstruct judgments',
        original_isc_controls='Original size/control tasks with represented original stimuli only; exclusions explicitly retained',
        auxiliary_decision_sha256=io.sha(output/'label_plan/auxiliary_decision.json')))
    study.previous.followup.save_manifest(destination, [Path(__file__), output/'registry.json', output/'objects/restricted228.csv'])


def _tasks(scope):
    output, _ = study.locations()
    return {p.stem.removesuffix('_trials'): pd.read_csv(p) for p in (output/'evaluation_plan'/scope).glob('*_trials.csv')}


def behavior(record, workers):
    from run_human_behavior_validation import run_predictions, simple_metrics
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior import reliability_tables, observed_paper_choices
    from .human_evaluation import _statistics_table
    from . import nova_comparisons as prior
    output, report = study.locations(); destination = report/'behavior'; destination.mkdir(exist_ok=True)
    protocol = json.loads((output/'evaluation_plan/protocol.json').read_text()); rows = []; maximum = []; parity = []
    common_tasks = _tasks('common')
    for c in record['contexts']:
        checkpoint = Path(c['checkpoint']); model, metadata = load_trained_model(checkpoint)
        if metadata['object_names'] != c['object_names'] or metadata['task_names'] != c['feature_ids']: raise ValueError('Evaluation checkpoint identities differ')
        common = run_predictions(model, c['condition'], c['seed'], common_tasks, c['object_names'], protocol['settings'], output/'predictions/common', checkpoint)
        check = item_fidelity(model, common_tasks, c['object_names'], study.previous.previous.UPSTREAM, 1e-5)
        if not check.passed.all(): raise ValueError('Original scorer parity failed')
        check['condition'] = c['condition']; check['seed'] = c['seed']; parity.append(check)
        rows.append(common)
        maximum.append(run_predictions(model, c['condition'], c['seed'], _tasks('max_'+c['condition']), c['object_names'], protocol['settings'], output/'predictions/maximum', checkpoint))
        print(json.dumps(dict(stage='original_behavior', condition=c['condition'], seed=c['seed'])), flush=True)
    # Recompute measurement mappings on the same common trials, not on historical full-domain trials.
    for condition in ['released', 'original_reconstructed', 'historical_human_min4', 'historical_human_min1']:
        for seed in range(4):
            model, names, checkpoint = prior.load_model(condition, seed)
            rows.append(run_predictions(model, condition, seed, common_tasks, names, protocol['settings'], output/'predictions/common', checkpoint))
    all_common = pd.concat(rows, ignore_index=True); all_maximum = pd.concat(maximum, ignore_index=True)
    all_common.to_csv(destination/'common_all_items.csv.gz', index=False); all_maximum.to_csv(destination/'maximum_all_items.csv.gz', index=False)
    pd.concat(parity).to_csv(destination/'original_scorer_parity.csv', index=False)
    simple_metrics(all_common[all_common.task.ne('phenomena')]).to_csv(destination/'common_per_seed.csv', index=False)
    simple_metrics(all_maximum[all_maximum.task.ne('phenomena')]).to_csv(destination/'maximum_per_seed.csv', index=False)
    from summarize_full_domain40 import phenomena_by_model
    phenomena_by_model(all_common[all_common.task.eq('phenomena')]).to_csv(destination/'qualitative_statistics.csv', index=False)
    human, preference = observed_paper_choices(common_tasks)
    human.to_csv(destination/'human_participant_choices.csv', index=False); preference.to_csv(destination/'human_preferences.csv', index=False)
    reliability, agreement = reliability_tables(common_tasks, 2000, study.config()['analysis_seed'])
    reliability.to_csv(destination/'human_reliability.csv', index=False); agreement.to_csv(destination/'human_participant_agreement.csv', index=False)
    _statistics_table(all_common[all_common.task.ne('phenomena')], report/'statistics', workers, 2000,
        study.config()['analysis_seed'], protocol['pairs'])
    # Maximum-coverage statistics are descriptive per model; never paired across different item sets.
    _statistics_table(all_maximum[all_maximum.task.ne('phenomena')], report/'maximum_statistics', workers, 2000,
        study.config()['analysis_seed'], [])


def representations(record):
    from .unified_training import encoder_values
    from .nova_comparisons import representation_metrics, remap_probes
    from iscci_validation.evaluation import make_evaluation_contexts, evaluate_model, compare_evaluations
    from iscci_validation.training import load_trained_model
    from .capacity_exposure import feature_probe_plan, feature_predictions, summarize_features
    from iscci_validation.behavior import item_table, cross_validated_mapping, metrics_for_items
    from .nova_stage1_comparisons import matched_triplets
    from . import luna_stage1_figures as triplets, luna_epoch_extension as extension
    from isc_cleanroom_independent_scoring import cosine_matrix
    output, report = study.locations(); destination = report/'representations'; destination.mkdir(exist_ok=True)
    matched = pd.read_csv(output/'objects/matched277.csv'); restricted = pd.read_csv(output/'objects/restricted228.csv')
    human = pd.read_csv(output/'semantic_matrices/human277.csv', index_col=0).to_numpy(float)
    rows = []; direct = []; triplet_rows = []; learning = []
    variants = json.loads((extension.v4.OLD_REPORT/'source_data/mapping_variants.json').read_text())
    trials = triplets.original_trials(study.previous.previous.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
    common_trials, common_maps, excluded = matched_triplets(trials, variants, matched.original_index.tolist())
    pd.DataFrame(excluded).to_csv(destination/'excluded_original_triplets.csv', index=False)
    fullnova = pd.read_csv(output/'objects/nova787.csv')
    nova_lookup = {int(r.verified_original_index): r.nova_index for r in fullnova.dropna(subset=['verified_original_index']).itertuples()}
    common_items = item_table('similarity', _tasks('common')['similarity'])[0]; nameindex = {n: i for i, n in enumerate(restricted.current_object)}
    for e in record['encoders']:
        values, _ = encoder_values(record, e['id'])
        matrix = pd.read_csv(e['matrix'], index_col=0).to_numpy(float)
        if len(values) == 350: indices = matched.original_index.to_numpy(int)
        elif len(values) == 277: indices = np.arange(277)
        else: indices = np.array([nova_lookup[int(i)] for i in matched.original_index])
        for level, source in [('raw_features', matrix), ('semantic_activations', values)]:
            common = source[indices]
            rows.append(dict(condition=e['condition'], seed=e['seed'], level=level, scope='matched277',
                **representation_metrics(common, matched.category, human)))
            if len(source) == 350:
                categories = pd.read_csv(output/'objects/original350.csv').category
                reference = pd.read_csv(output/'semantic_matrices/human350.csv', index_col=0).to_numpy(float)
            elif len(source) == 277:
                categories = matched.category; reference = human
            else:
                categories = pd.read_csv(output/'objects/nova787_aux.csv').category_label
                reference = matrix
            full_metrics = representation_metrics(source, categories, reference)
            if len(source) == 787: full_metrics['human_rdm_spearman'] = np.nan
            rows.append(dict(condition=e['condition'], seed=e['seed'], level=level, scope='full_training_inventory',
                category_source='automated_original_compatible_3way' if len(source) == 787 else 'original_source_metadata', **full_metrics))
            if level == 'semantic_activations' or e['seed'] == 0:
                predicted = []
                for variant, part in common_trials.items(): predicted += triplets.trial_predictions(cosine_matrix(common), part, {variant: common_maps[variant]}, level+':'+e['condition'], e['seed'])
                triplet_rows.extend(predicted)
                sim = 1-squareform(pdist(common[restricted.matched_index.to_numpy(int)], 'cosine'))
                frame = common_items.copy(); frame['prediction'] = [sim[nameindex[a], nameindex[b]] for a, b in zip(frame['Premise 1'], frame.Conclusion)]
                frame['condition'] = e['condition']; frame['seed'] = e['seed']; frame['level'] = level
                direct.append(cross_validated_mapping(frame, 5))
        folder = Path(e['checkpoint']).parent.parent
        if (folder/'learning_curves.csv').exists():
            curve = pd.read_csv(folder/'learning_curves.csv'); curve = curve[curve.epoch <= 40].copy()
            curve['condition'] = e['condition']; curve['seed'] = e['seed']; learning.append(curve)
    pd.DataFrame(rows).to_csv(destination/'raw_and_hub_geometry.csv', index=False)
    pd.DataFrame(triplet_rows).to_csv(destination/'original_triplet_items.csv.gz', index=False)
    triplets.summarize_trials(pd.DataFrame(triplet_rows), 2000).to_csv(destination/'original_triplet_statistics.csv', index=False)
    if learning: pd.concat(learning).to_csv(destination/'semantic_learning_curves.csv', index=False)
    frame = pd.concat(direct); frame.to_csv(destination/'direct_similarity_items.csv.gz', index=False)
    pd.DataFrame([dict(level=level, condition=condition, seed=seed, dataset=dataset, **metrics_for_items(part))
        for (level, condition, seed, dataset), part in frame.groupby(['level', 'condition', 'seed', 'dataset'])]).to_csv(destination/'direct_similarity_statistics.csv', index=False)
    settings = json.loads((output/'evaluation_plan/protocol.json').read_text())['settings']['evaluation']
    probes = make_evaluation_contexts(228, settings['pair_contexts'], settings['rdm_contexts'], settings['context_dependent_rdm_contexts'], settings['seed'])
    np.savez_compressed(destination/'common_named_probes.npz', **probes)
    geometry = []; membership = []; evaluations = {}
    for c in record['contexts']:
        model, _ = load_trained_model(Path(c['checkpoint'])); cache = output/'representation_cache'/f"{c['condition']}_seed{c['seed']}.npz"; cache.parent.mkdir(exist_ok=True)
        if cache.exists(): result = dict(np.load(cache))
        else:
            result = evaluate_model(model, remap_probes(probes, restricted.current_object.tolist(), c['object_names']))
            np.savez_compressed(cache, **result)
        evaluations[c['condition'], c['seed']] = result
        path = output/'membership'/f"{c['condition']}_seed{c['seed']}.csv.gz"; path.parent.mkdir(exist_ok=True)
        matrix = pd.read_csv(c['matrix'], index_col=0).astype(np.int8)
        if path.exists(): features = pd.read_csv(path)
        else:
            features = feature_predictions(model, matrix, feature_probe_plan(matrix, study.config()['analysis_seed']))
            features.to_csv(path, index=False)
        summary = summarize_features(features); summary['condition'] = c['condition']; summary['seed'] = c['seed']; membership.append(summary)
    for (condition, seed), result in evaluations.items():
        reference = ('human277_restricted228_min4', seed)
        if reference in evaluations: geometry.append(dict(condition=condition, seed=seed, reference=reference[0], **compare_evaluations(result, evaluations[reference])))
    pd.DataFrame(geometry).to_csv(destination/'context_dependent_geometry.csv', index=False)
    pd.concat(membership).to_csv(destination/'membership_by_prevalence.csv', index=False)


def figures_and_report(record):
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); output, report = study.locations(); destination = report/'figures'; destination.mkdir(exist_ok=True)
    registry = pd.read_csv(report/'experiment_registry.csv')
    panels = [('objects', 'Training Objects'), ('features', 'Semantic / Context Features')]
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    for ax, (field, title) in zip(axes, panels):
        frame = registry[registry.seed.eq(0)].copy(); labels = frame.stage+': '+frame.condition
        ax.barh(labels, frame[field], color='#378b85'); ax.set_title(title); ax.tick_params(axis='y', labelsize=6)
    fig.tight_layout(); fig.savefig(destination/'training_coverage.png', dpi=170); plt.close(fig)
    per_seed = pd.read_csv(report/'behavior/common_per_seed.csv')
    numeric = per_seed.select_dtypes('number').columns.difference(['seed'])
    summary = per_seed.groupby(['condition', 'task', 'dataset'])[numeric].agg(['mean', 'std'])
    summary.to_csv(report/'all_dataset_seed_summary.csv')
    # Preserve individual datasets; correlations/preferences retain their distinct meanings.
    if 'pearson' in per_seed:
        pivot = per_seed.pivot_table(index='condition', columns=['task', 'dataset'], values='pearson', aggfunc='mean')
        fig, ax = plt.subplots(figsize=(18, 18)); im = ax.imshow(pivot.to_numpy(), aspect='auto', vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set_yticks(range(len(pivot)), pivot.index, fontsize=6); ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=90, fontsize=7)
        ax.set_title('Common Human Items: Pearson Correlation (Not Paper Preference Statistics)'); fig.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(destination/'all_original_datasets.png', dpi=170); plt.close(fig)
    geometry = pd.read_csv(report/'representations/raw_and_hub_geometry.csv')
    geometry = geometry[geometry.scope.eq('matched277')]
    frame = geometry.pivot_table(index='condition', columns='level', values='human_rdm_spearman')
    ax = frame.plot.bar(figsize=(13, 5), ylabel='Human RDM Spearman'); ax.figure.tight_layout(); ax.figure.savefig(destination/'raw_vs_hub_geometry.png', dpi=170); plt.close(ax.figure)
    curves = report/'representations/semantic_learning_curves.csv'
    if curves.exists():
        data = pd.read_csv(curves); fig, ax = plt.subplots(figsize=(12, 5))
        for name, part in data.groupby('condition'):
            curve = part.groupby('epoch').true_bce.mean(); ax.plot(curve.index, curve, label=name)
        ax.set(xlabel='Epoch', ylabel='True Training BCE'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(destination/'isc_learning_curves.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in sorted({e['condition'] for e in record['encoders']}):
        e = next(e for e in record['encoders'] if e['condition'] == name)
        x = pd.read_csv(e['matrix'], index_col=0).to_numpy(); counts = x.sum(0)
        axes[0].hist(counts, bins=[.5, 1.5, 3.5, 7.5, 15.5, 31.5, 63.5, 127.5, 255.5, 787.5], histtype='step', label=name)
        axes[1].scatter(x.shape[1], x.mean(), label=name)
    axes[0].set(xscale='log', yscale='log', xlabel='Feature Prevalence', ylabel='Feature Count'); axes[0].legend(fontsize=6)
    axes[1].set(xlabel='Features', ylabel='Matrix Density'); fig.tight_layout(); fig.savefig(destination/'feature_prevalence_density.png', dpi=170); plt.close(fig)
    coverage = pd.read_csv(output/'evaluation_plan/coverage.csv')
    coverage = coverage[coverage.task.ne('phenomena')].groupby('scope')[['original_items', 'retained']].sum()
    ax = (coverage.retained/coverage.original_items).plot.barh(figsize=(12, 16), xlabel='Fraction of Original Human Items Retained', color='#378b85')
    ax.figure.tight_layout(); ax.figure.savefig(destination/'human_evaluation_coverage.png', dpi=170); plt.close(ax.figure)
    if 'pearson' in per_seed:
        macro = per_seed[per_seed.task.isin(['similarity', 'induction'])].groupby(['condition', 'task', 'seed']).pearson.mean().reset_index()
        for subset, filename in [(macro[macro.condition.str.contains('nova')], 'matched_vs_expanded_nova'),
                (macro[macro.condition.str.contains('restricted|expanded|intersection')], 'restricted_vs_expanded')]:
            table = subset.groupby(['condition', 'task']).pearson.mean().unstack('task')
            ax = table.plot.barh(figsize=(12, max(6, len(table)*.26)), xlim=(-1, 1), xlabel='Descriptive Macro-Average Dataset Pearson')
            ax.figure.tight_layout(); ax.figure.savefig(destination/(filename+'.png'), dpi=170); plt.close(ax.figure)
        table = macro.assign(base=macro.condition.str.replace(r'_min[14]$', '', regex=True), cutoff=macro.condition.str.extract(r'_min([14])$')[0])
        table = table.pivot_table(index=['base', 'task'], columns='cutoff', values='pearson')
        if {'1', '4'} <= set(table):
            fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(table['4'], table['1']); ax.plot([-1, 1], [-1, 1], color='gray')
            ax.set(xlabel='At Least Four Positive Objects', ylabel='All Nonempty Features', title='Human Prediction by Context Eligibility')
            fig.tight_layout(); fig.savefig(destination/'filtered_vs_unfiltered.png', dpi=170); plt.close(fig)
        associations = []
        semantic = geometry[geometry.level.eq('semantic_activations')].set_index(['condition', 'seed']).human_rdm_spearman
        context_encoder = {c['condition']: next(e['condition'] for e in record['encoders'] if c['encoder_id'] in e['aliases']) for c in record['contexts']}
        from scipy.stats import spearmanr
        for task, part in macro.groupby('task'):
            part = part.copy(); part['encoder'] = part.condition.map(context_encoder)
            part['hub_rdm'] = [semantic.get((c, s), np.nan) for c, s in zip(part.encoder, part.seed)]
            condition_means = part.groupby('condition')[['hub_rdm', 'pearson']].mean().dropna()
            associations.append(dict(task=task, conditions=len(condition_means), spearman=float(spearmanr(condition_means.hub_rdm, condition_means.pearson).statistic),
                exploratory=True, caveat='Dependent conditions sharing encoders and domains; descriptive association, not independent causal evidence'))
        pd.DataFrame(associations).to_csv(report/'rdm_vs_behavior_association.csv', index=False)
    fig, ax = plt.subplots(figsize=(12, 4)); ax.axis('off')
    for y, text in [(1., 'Original: Human350 Semantic Norms -> ISC40 -> Frozen Hub -> Separate Human293 Context Norms -> ISC-CI400'),
                    (.6, 'Unified: Same Semantic Matrix -> ISC40 -> Frozen Hub -> Restricted or Expanded Semantic Contexts -> ISC-CI400'),
                    (.2, 'Matched: Human / V5 / V6 / Constrained Random / NOVA; 277 Semantic Objects, 228 or277 Context Objects')]:
        ax.text(.02, y, text, fontsize=10, va='center', transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(destination/'pipeline_comparison.png', dpi=170); plt.close(fig)
    text = '# Unified and Expanded ISC / ISC-CI Results\n\n'+json.dumps(record['counts'], indent=2)+'\n\n'
    text += 'All primary ISC40/ISC-CI400 fits are complete. Exact-match checkpoints were reused. See experiment_registry.csv for every seed and training domain.\n\n'
    text += 'Primary comparisons use identical verified common human items. Maximum coverage is reported separately, not treated as paired. Original paper statistics, supplementary correlations and qualitative simulations remain distinct. Seed uncertainty is not random-matrix uncertainty.\n\n'
    text += 'New auxiliary labels are automated, category-aware extensions of the source convention, not human ground truth. Every primary object has numeric labels; confidence and disagreement remain provenance. The verified-only supervision condition is a separate sensitivity.\n\n'
    text += 'NOVA publishes787 rows (paper786);331 globally empty columns are preserved in the audit and excluded from training. The reported1424 selected human triplets were not found in the public matrix repository and are not fabricated.\n\n'
    text += 'Read statistics/summary_statistics.csv and paired contrasts for uncertainty; all_dataset_seed_summary.csv is descriptive. No behavioral results selected features, labels, thresholds or training duration.\n'
    (report/'RESULTS.md').write_text(text)


def run(workers=2):
    from .unified_training import require_registry
    record = require_registry(); output, report = study.locations()
    if not (output/'training_complete.json').exists(): raise ValueError('Training incomplete')
    prepare(record); torch.set_num_threads(1)
    from .unified_controls import compare as control_comparison
    control_comparison(record)
    behavior(record, workers); representations(record); figures_and_report(record)
    study.previous.followup.save_manifest(report/'completed', [output/'registry.json', output/'training_complete.json', Path(__file__)])
