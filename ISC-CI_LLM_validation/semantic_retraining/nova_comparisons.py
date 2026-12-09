"""Read-only NOVA versus historical human/LLM evaluation on frozen common items."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import torch

from . import nova_matched as study
from . import nova_only_training as trained

OUTPUT = study.ROOT/'artifacts/nova_only_comparisons_20261208_v2'
REPORT = study.ROOT/'reports/nova_only_comparisons_20261208_v2'
SEED = study.config()['analysis_seed']
REPETITIONS = study.config()['bootstrap_repetitions']


def primary_conditions():
    return ['released', 'original_reconstructed'] + [f'{c}_min{m}' for c in
        ['historical_human', 'v5_nli', 'v6_k10', 'v6_k10_random', 'nova'] for m in [4, 1]]


def primary_pairs():
    pairs = []
    for m in [4, 1]:
        pairs += [(f'nova_min{m}', f'{c}_min{m}') for c in
            ['historical_human', 'v5_nli', 'v6_k10', 'v6_k10_random']]
        pairs += [(f'nova_min{m}', c) for c in ['released', 'original_reconstructed']]
    return pairs+[('nova_min1', 'nova_min4')]


def freeze_protocol(path, protocol):
    study.previous.io.freeze(path, json.loads(json.dumps(protocol)))


def remap_probes(probes, common_names, model_names):
    if len(set(model_names)) != len(model_names) or not set(common_names) <= set(model_names):
        raise ValueError('Verified common objects must exist uniquely in each model')
    lookup = {name: i for i, name in enumerate(model_names)}
    indices = np.array([lookup[name] for name in common_names]+[len(model_names)], dtype=np.int64)
    result = {key: value.copy() for key, value in probes.items()}
    result['contexts'] = indices[probes['contexts']]
    result['query_objects'] = indices[probes['query_objects']]
    return result


def verify_common_items(predictions, reference):
    keys = ['task', 'dataset', 'item_id']
    reference = reference[keys+['human', 'paper_selected']].drop_duplicates(keys).sort_values(keys).reset_index(drop=True)
    for _, group in predictions.groupby(['condition', 'seed']):
        if group.duplicated(keys).any(): raise ValueError('Repeated evaluation item')
        actual = group.sort_values(keys).reset_index(drop=True)
        if not actual[keys].equals(reference[keys]): raise ValueError('Common original evaluation items differ')
        if not np.allclose(actual.human, reference.human, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError('Observed human values changed')
        if not np.array_equal(actual.paper_selected, reference.paper_selected):
            raise ValueError('Original scoring selection changed')


def prepare():
    inputs, _ = study.locations(); study.prepare()
    completion = json.loads((trained.OUTPUT/'training_complete.json').read_text())
    if not completion['complete']: raise ValueError('Complete NOVA training required')
    study.previous.verify(completion['files'])
    study.previous.verify(json.loads((trained.OUTPUT/'sources.json').read_text()))
    OUTPUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    settings = json.loads((study.ROOT/'configs/v4_human_behavior_validation.json').read_text())
    settings['frozen_nova_subset_sha256'] = study.previous.io.sha(inputs/'evaluation/frozen_subset.json')
    subset = json.loads((inputs/'evaluation/frozen_subset.json').read_text())
    tasks = {}
    for task, digest in subset['task_files'].items():
        path = inputs/'evaluation'/f'{task}_trials.csv'
        if study.previous.io.sha(path) != digest: raise ValueError('Frozen human trials changed')
        tasks[task] = pd.read_csv(path)
    protocol = dict(simulation_settings=settings, bootstrap_repetitions=REPETITIONS, analysis_seed=SEED,
        primary_conditions=primary_conditions(), paired_contrasts=primary_pairs(),
        object_domain='NOVA277 ISC/228 ISC-CI, historical350/293; identical retained human items only',
        no_matched_training_domain_claim=True, no_training=True, no_paid_calls=True,
        uncertainty='Existing crossed cluster-item and seed bootstrap; four paired training seeds. Fixed CV predictions inside bootstrap.',
        statistic_warning='Thematic/nonmonotonicity paper preference statistics are not directional agreement with humans',
        representation_policy='Identical named supports/queries, remapped padding index per model. Compare RDMs, never hidden coordinates.')
    freeze_protocol(OUTPUT/'protocol.json', protocol)
    return inputs, tasks, settings


def behavior():
    from run_human_behavior_validation import run_predictions, simple_metrics
    from iscci_validation.behavior import observed_paper_choices, reliability_tables, item_table
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.training import load_trained_model
    inputs, tasks, settings = prepare(); destination = REPORT/'behavior'
    if study.followup.complete(destination): return
    torch.set_num_threads(1)
    cache_source = study.ROOT/'artifacts/nova_only_comparisons_20261208_v1/behavior'
    if cache_source.exists() and not (OUTPUT/'behavior').exists():
        shutil.copytree(cache_source, OUTPUT/'behavior')
        study.previous.io.freeze(OUTPUT/'prediction_cache_reuse.json', dict(source=str(cache_source),
            policy='Existing run_predictions verifies exact checkpoint/protocol/source signatures and all cached output hashes; original scorer parity is still checked again. No model/scoring changes.'))
    historical_path = study.locations()[1]/'historical_predictions_common_items.csv.gz'
    historical = pd.read_csv(historical_path, low_memory=False)
    reference = pd.concat([item_table(task, data)[0] for task, data in tasks.items() if task != 'phenomena'], ignore_index=True)
    verify_common_items(historical, reference)
    names = pd.read_csv(inputs/'projection.csv').current_object.tolist(); rows = []; checks = []; sources = [historical_path]
    for minimum in [4, 1]:
        for seed in range(4):
            folder = trained.OUTPUT/'stage2'/f'nova_min{minimum}'/f'seed_{seed}'
            study.previous.verify(json.loads((folder/'complete.json').read_text())['files'])
            checkpoint = folder/'checkpoint.pt'; model, metadata = load_trained_model(checkpoint)
            if metadata['object_names'] != names: raise ValueError('Model names differ from verified common projection')
            expected = torch.cat([torch.from_numpy(np.load(folder/'frozen_embeddings.npy')), torch.zeros(1, 64)])
            if not torch.equal(expected, model.input_to_independent.weight): raise ValueError('Frozen semantic table changed')
            check = item_fidelity(model, tasks, names, study.previous.UPSTREAM, 1e-5)
            if not check.passed.all(): raise ValueError('Original scorer parity failed')
            check['condition'] = f'nova_min{minimum}'; check['seed'] = seed; checks.append(check)
            predictions = run_predictions(model, f'nova_min{minimum}', seed, tasks, names, settings, OUTPUT/'behavior', checkpoint)
            verify_common_items(predictions[predictions.task.ne('phenomena')], reference)
            rows.append(predictions); sources += [checkpoint, folder/'frozen_embeddings.npy']
            print(json.dumps(dict(stage='behavior', minimum=minimum, seed=seed, completed=True)), flush=True)
    new = pd.concat(rows, ignore_index=True)
    combined = pd.concat([historical, new[new.task.ne('phenomena')]], ignore_index=True)
    verify_common_items(combined, reference)
    combined.to_csv(destination/'all_behavior_items.csv.gz', index=False)
    new[new.task.eq('phenomena')].to_csv(destination/'nova_qualitative_items.csv.gz', index=False)
    simple_metrics(combined).to_csv(destination/'per_seed_metrics.csv', index=False)
    pd.concat(checks).to_csv(destination/'original_scorer_parity.csv', index=False)
    participant, human = observed_paper_choices(tasks)
    participant.to_csv(destination/'human_participant_choices.csv', index=False); human.to_csv(destination/'human_preference_summary.csv', index=False)
    reliability, agreement = reliability_tables(tasks, 100, SEED)
    reliability.to_csv(destination/'human_reliability.csv', index=False); agreement.to_csv(destination/'human_participant_agreement.csv', index=False)
    from summarize_full_domain40 import phenomena_by_model
    phenomena_by_model(new[new.task.eq('phenomena')]).to_csv(destination/'nova_qualitative_statistics.csv', index=False)
    study.followup.save_manifest(destination, sources+[Path(__file__), OUTPUT/'protocol.json', inputs/'evaluation/frozen_subset.json'])


def statistics(workers):
    prepare(); behavior()
    from .human_evaluation import _statistics_table
    destination = REPORT/'statistics'
    if study.followup.complete(destination): return
    path = REPORT/'behavior/all_behavior_items.csv.gz'; frame = pd.read_csv(path, low_memory=False)
    _statistics_table(frame, destination, workers, REPETITIONS, SEED, primary_pairs())
    study.followup.save_manifest(destination, [path, Path(__file__), OUTPUT/'protocol.json'])


def load_model(condition, seed):
    from iscci_validation.training import load_trained_model
    old = study.previous
    if condition.startswith('nova_'):
        path = trained.OUTPUT/'stage2'/condition/f'seed_{seed}/checkpoint.pt'
    elif condition.startswith(('v5_nli_', 'v6_k10_')):
        path = old.locations()[0]/'stage2'/condition/f'seed_{seed}/checkpoint.pt'
    elif condition.startswith('historical_human_'):
        root = old.PARENT if condition.endswith('min4') else old.RARE
        path = root/'models/human'/f'seed_{seed}/checkpoint.pt'
    elif condition == 'released':
        from evaluate_validation import released_model
        path = old.UPSTREAM/f'models/1and2shot_isc-seed{seed}.pt'
        model = released_model(path)
        names = json.loads((old.PARENT/'model_registry.json').read_text())['object_names']
        return model, names, path
    elif condition == 'original_reconstructed':
        path = study.ROOT/'artifacts/semantic_retraining_human_behavior_20261103/original_baseline/models'/f'seed_{seed}/checkpoint.pt'
    else: raise ValueError('No frozen primary checkpoint for '+condition)
    model, metadata = load_trained_model(path)
    return model, metadata['object_names'], path


def representation_metrics(values, categories, reference):
    x = np.asarray(values, float); categories = np.asarray(categories)
    distance = pdist(x, 'cosine'); target = pdist(np.asarray(reference, float), 'cosine')
    finite = np.isfinite(distance) & np.isfinite(target)
    a, b = np.triu_indices(len(x), 1); same = categories[a] == categories[b]
    residual = x-x.mean(0); eigen = np.maximum(np.linalg.eigvalsh(residual@residual.T), 0)
    return dict(human_rdm_spearman=float(spearmanr(distance[finite], target[finite]).statistic),
        within_cosine=float(np.nanmean((1-distance)[same])), between_cosine=float(np.nanmean((1-distance)[~same])),
        effective_dimension=float(eigen.sum()**2/(eigen@eigen)) if eigen@eigen else 0.,
        activation_mean=float(x.mean()), activation_sd=float(x.std()))


def geometry():
    from iscci_validation.evaluation import make_evaluation_contexts, evaluate_model, compare_evaluations
    from iscci_validation.behavior import item_table, metrics_for_items, cross_validated_mapping
    from .capacity_exposure import feature_probe_plan, feature_predictions, summarize_features
    inputs, tasks, settings = prepare(); destination = REPORT/'representations'
    if study.followup.complete(destination): return
    torch.set_num_threads(1)
    projection = pd.read_csv(inputs/'projection.csv'); names = projection.current_object.tolist()
    objects = pd.read_csv(inputs/'objects.csv'); categories = objects.category.to_numpy()
    human = pd.read_csv(inputs/'stage1_matrices/human.csv', index_col=0).to_numpy(float)
    parameters = settings['evaluation']
    probes = make_evaluation_contexts(len(names), parameters['pair_contexts'], parameters['rdm_contexts'],
        parameters['context_dependent_rdm_contexts'], parameters['seed'])
    np.savez_compressed(destination/'common_named_probes.npz', **probes)
    sources = [Path(__file__), OUTPUT/'protocol.json']; evaluations = {}; rows = []; membership = []; semantic = []
    for condition in primary_conditions():
        for seed in range(4):
            model, model_names, path = load_model(condition, seed); sources.append(path)
            cache = OUTPUT/'representations'/f'{condition}_seed{seed}.npz'; cache.parent.mkdir(exist_ok=True)
            if cache.exists(): evaluation = dict(np.load(cache))
            else:
                evaluation = evaluate_model(model, remap_probes(probes, names, model_names))
                np.savez_compressed(cache, **evaluation)
            evaluations[condition, seed] = evaluation
            lookup = {name: i for i, name in enumerate(model_names)}
            embedding = model.input_to_independent.weight.detach().numpy()[[lookup[n] for n in names]]
            reference = human[projection.matched_index.to_numpy(int)]
            category = categories[projection.matched_index.to_numpy(int)]
            semantic.append(dict(condition=condition, seed=seed, **representation_metrics(embedding, category, reference)))
            if condition.startswith('nova_'):
                matrix = pd.read_csv(inputs/'contexts'/f'{condition}.csv', index_col=0).astype(np.int8)
                path = OUTPUT/'membership'/f'{condition}_seed{seed}.csv.gz'; path.parent.mkdir(exist_ok=True)
                if path.exists(): features = pd.read_csv(path)
                else:
                    features = feature_predictions(model, matrix, feature_probe_plan(matrix, SEED))
                    features.to_csv(path, index=False)
                summary = summarize_features(features); summary['condition'] = condition; summary['seed'] = seed; membership.append(summary)
            print(json.dumps(dict(stage='representation', condition=condition, seed=seed)), flush=True)
    for (condition, seed), result in evaluations.items():
        for reference in primary_conditions():
            if reference != condition:
                rows.append(dict(condition=condition, reference=reference, seed=seed,
                    **compare_evaluations(result, evaluations[reference, seed])))
    pd.DataFrame(rows).to_csv(destination/'context_and_dependent_agreement.csv', index=False)
    pd.DataFrame(semantic).to_csv(destination/'semantic_activation_geometry.csv', index=False)
    pd.concat(membership).to_csv(destination/'nova_membership_by_prevalence.csv', index=False)
    # Keep direct matrix/semantic similarity predictions separate from fully trained ISC-CI scores.
    items = item_table('similarity', tasks['similarity'])[0]; direct = []
    named = {n: i for i, n in enumerate(names)}
    for source in ['human', 'v5', 'v6', 'v6_random', 'nova']:
        matrix = pd.read_csv(inputs/'stage1_matrices'/f'{source}.csv', index_col=0).to_numpy(float)
        raw = matrix[projection.matched_index.to_numpy(int)]
        for level, seed, values in [('raw_features', 0, raw)]:
            sim = 1-squareform(pdist(values, 'cosine')); predicted = items.copy()
            predicted['prediction'] = [sim[named[a], named[b]] for a, b in zip(items['Premise 1'], items.Conclusion)]
            predicted['condition'] = source; predicted['seed'] = seed; predicted['level'] = level
            direct.append(cross_validated_mapping(predicted, 5))
    for seed in range(4):
        folder = trained.OUTPUT/'stage1/nova'/f'seed_{seed}'
        for epoch in [5, 10, 20, 30, 40]:
            path = folder/f'epoch_{epoch:03d}/semantic_representations.npz'; sources.append(path)
            with np.load(path) as snapshot: hub = snapshot['hub']
            semantic.append(dict(condition='nova_stage1', seed=seed, epoch=epoch,
                **representation_metrics(hub, categories, human)))
            if epoch == 40:
                sim = 1-squareform(pdist(hub[projection.matched_index.to_numpy(int)], 'cosine')); predicted = items.copy()
                predicted['prediction'] = [sim[named[a], named[b]] for a, b in zip(items['Premise 1'], items.Conclusion)]
                predicted['condition'] = 'nova'; predicted['seed'] = seed; predicted['level'] = 'semantic_activations'
                direct.append(cross_validated_mapping(predicted, 5))
    pd.DataFrame(semantic).to_csv(destination/'all_semantic_geometry_and_learning.csv', index=False)
    pd.concat(direct).to_csv(destination/'direct_similarity_items.csv.gz', index=False)
    direct_rows = []
    for (level, condition, seed, dataset), part in pd.concat(direct).groupby(['level', 'condition', 'seed', 'dataset']):
        direct_rows.append(dict(level=level, condition=condition, seed=seed, dataset=dataset, **metrics_for_items(part)))
    pd.DataFrame(direct_rows).to_csv(destination/'direct_similarity_statistics.csv', index=False)
    study.followup.save_manifest(destination, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['behavior', 'statistics', 'geometry', 'figures', 'all'], default='all')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4); args = parser.parse_args()
    if args.stage in ['behavior', 'all']: behavior()
    if args.stage in ['statistics', 'all']: statistics(args.workers)
    if args.stage in ['geometry', 'all']: geometry()
    if args.stage in ['figures', 'all']:
        from .nova_comparison_figures import run
        run()


if __name__ == '__main__': main()
