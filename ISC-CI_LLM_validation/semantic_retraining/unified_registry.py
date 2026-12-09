"""Prespecified, deduplicated unified ISC40/ISC-CI400 experiment registry."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from iscci_validation.dataio import matrix_sha256
from . import unified_expansion as study


def deduplicate(rows):
    unique = {}
    for row in rows:
        if row['signature'] not in unique: unique[row['signature']] = dict(row, aliases=[])
        unique[row['signature']]['aliases'].append(row['id'])
    return list(unique.values())


def matching_semantic_signature(expected, saved):
    return all(expected.get(k) == saved.get(k) for k in ['target_sha256', 'seed', 'objects', 'feature_ids'])


def read_labels(path):
    frame = pd.read_csv(path)
    if 'feature_id' not in frame and 'index' in frame: frame = frame.rename(columns={'index': 'feature_id'})
    if not {'feature_id', 'task_id'} <= set(frame) or frame.feature_id.duplicated().any(): raise ValueError('Invalid task label inventory')
    return frame


def display_names(roster):
    names = roster.display_name.copy()
    if 'legacy_current_object' in roster:
        available = roster.legacy_current_object.notna() & roster.legacy_current_object.astype(str).str.strip().ne('')
        names.loc[available] = roster.loc[available, 'legacy_current_object']
    if names.isna().any() or names.duplicated().any(): raise ValueError('Object display identity is not unique')
    return names.astype(str).tolist()


def context_diagnostics(matrix):
    prevalence = matrix.sum(0).astype(int)
    return dict(objects=len(matrix), features=matrix.shape[1], density=float(matrix.to_numpy().mean()),
        singleton_features=int(prevalence.eq(1).sum()), feature_prevalence=prevalence.tolist(),
        expected_episodes_per_feature=400*1024/matrix.shape[1],
        effective_support='Original capped sampler: min(requested1or2, positive objects), then zero padding to2',
        expected_query_positive_prevalence=float(matrix.to_numpy().mean()))


def dataset_for(condition):
    output, _ = study.locations()
    matrix = pd.read_csv(output/'semantic_matrices'/f'{condition}.csv', index_col=0).astype(np.int8)
    label_condition = 'nova787' if condition.startswith('nova787') else condition
    labels = read_labels(output/'task_labels'/f'{label_condition}.csv')
    if not set(matrix.columns) <= set(labels.feature_id): raise ValueError('Missing retained semantic task IDs')
    labels = labels.set_index('feature_id').loc[matrix.columns].reset_index()
    if 'feature_id' not in labels: labels = labels.rename(columns={'index': 'feature_id'})
    if condition.startswith('nova787'): aux = pd.read_csv(output/'objects/nova787_aux.csv')
    elif condition.endswith('350'): aux = pd.read_csv(output/'objects/original350_aux.csv')
    else: aux = pd.read_csv(output/'objects/matched277_aux.csv')
    if condition == 'nova787_verified_aux':
        roster = pd.read_csv(output/'objects/nova787.csv')
        aux = aux.copy(); aux.loc[roster.verified_original_index.isna().to_numpy(), ['size_label', 'category_label']] = np.nan
    assignments = dict(zip(labels.feature_id, map(int, labels.task_id)))
    return study.auxiliary_dataset(matrix, assignments, aux), matrix, labels, aux


def prepare_random():
    output, report = study.locations(); marker = output/'matched_random.json'
    if marker.exists():
        study.previous.previous.verify(json.loads(marker.read_text())['files']); return
    base = pd.read_csv(output/'semantic_matrices/v5277.csv', index_col=0).astype(np.int8)
    full = pd.read_csv(output/'semantic_matrices/v6277.csv', index_col=0).astype(np.int8)
    # Retain all original columns while swapping; remove empty columns only afterwards.
    source = study.previous.previous.locations()[0]
    allbase = pd.read_csv(source/'data/v5_nli.csv', index_col=0).astype(np.int8)
    allfull = pd.read_csv(source/'data/v6_k10.csv', index_col=0).astype(np.int8)
    objects = pd.read_csv(output/'objects/matched277.csv'); indices = objects.original_index.to_numpy(int)
    base = allbase.iloc[indices].copy(); full = allfull.iloc[indices].copy()
    with np.load(source/'random_completion.npz') as z: pool = z['candidate_pool'][indices].astype(bool)
    restricted = pd.read_csv(output/'objects/restricted228.csv').matched_index.to_numpy(int)
    weights = np.zeros(277, int); weights[restricted] = 1
    original_additions = full.to_numpy(bool) & ~base.to_numpy(bool)
    randomized, audit = study.previous.previous.random_completion(original_additions, pool,
        study.config()['randomization_seed'], swaps_per_edge=5, max_proposals=2000000, row_weights=weights)
    values = base.to_numpy(bool) | randomized
    if not np.array_equal(values.sum(0), full.to_numpy().sum(0)) or not np.array_equal(values.sum(1), full.to_numpy().sum(1)):
        raise ValueError('Matched randomized feature margins changed')
    matrix = pd.DataFrame(values, index=objects.object_id, columns=full.columns).astype(np.int8)
    matrix = matrix.loc[:, matrix.sum(0).gt(0)]
    path = output/'semantic_matrices/random277.csv'; matrix.to_csv(path)
    labels = pd.read_csv(source/'task_labels/canonical_tasks.csv').set_index('feature_id').loc[matrix.columns].reset_index()
    labelpath = output/'task_labels/random277.csv'; labels.to_csv(labelpath, index=False)
    io.freeze(marker, dict(audit=audit, source_fixed=True, exact_277_object_and_feature_margins=True,
        restricted228_feature_margins_also_preserved=True, structural_zeros='Frozen original K10 pool',
        files={str(p): io.sha(p) for p in [path, labelpath]}))
    io.freeze(report/'matched_randomization.json', json.loads(marker.read_text()))


def _semantic_candidate(condition, seed, dataset):
    root = study.ROOT; old = study.previous.locations()[0]
    expected = dict(target_sha256=study.encoder_fingerprint(dataset), seed=seed,
        objects=dataset.object_ids, feature_ids=dataset.feature_ids)
    if condition == 'human350':
        folder = root/'artifacts/luna_isc_70epochs_20261206_v1/training/human_stage1_350_original_tasks_fulltargets'/f'seed_{seed}/epoch_040'
        from .original_isc import original_dataset
        original = original_dataset(study.previous.previous.SOURCE, corrected=True)
        if study.encoder_fingerprint(original) != expected['target_sha256']: raise ValueError('Original human targets differ')
        evidence = dict(kind='Exact original full-target data and row/task/pair order; native epoch40 certified epoch30-prefix lineage',
            target_sha256=expected['target_sha256'], complete_manifest=str(folder/'complete.json'))
    elif condition == 'v6350':
        folder = study.previous.previous.locations()[0]/'stage1/v6_k10'/f'seed_{seed}'
        from leuven_expansion import luna_automated_training as native, luna_automated as auto
        labels = read_labels(study.locations()[0]/'task_labels/v6350.csv')
        original = native.dataset(pd.read_csv(study.locations()[0]/'semantic_matrices/v6350.csv', index_col=0).astype(np.int8),
            dict(zip(labels.feature_id, map(int, labels.task_id))), auto.canonical_objects())
        if study.encoder_fingerprint(original) != expected['target_sha256']: raise ValueError('V6 native targets differ')
        evidence = dict(kind='Exact prior native V6 target/example fingerprint and frozen protocol',
            target_sha256=expected['target_sha256'], complete_manifest=str(folder/'complete.json'))
    elif condition in ['human277', 'v5277', 'v6277', 'nova277']:
        name = condition[:-3]; parent = root/'artifacts/nova_only_20261208_v2' if name == 'nova' else old
        folder = parent/'stage1'/name/f'seed_{seed}/epoch_040'
        if not (folder/'resume.pt').exists(): return None
        snapshot = torch.load(folder/'resume.pt', weights_only=True, map_location='cpu')
        if snapshot['epoch'] != 40 or not matching_semantic_signature(expected, snapshot['signature']): return None
        evidence = dict(kind='Exact target/object/feature/order/seed signature', signature=snapshot['signature'],
            complete_manifest=str(folder/'manifest.json'))
    else: return None
    checkpoint = folder/'model.pt'
    if not checkpoint.exists() or not Path(evidence['complete_manifest']).exists(): return None
    manifest = json.loads(Path(evidence['complete_manifest']).read_text())
    study.previous.previous.verify({str(Path(p) if Path(p).is_absolute() else folder/p): digest
        for p, digest in manifest['files'].items()})
    evidence.update(checkpoint=str(checkpoint), checkpoint_sha256=io.sha(checkpoint))
    return evidence


def prepare():
    study.prepare_core(); output, report = study.locations(); marker = output/'registry.json'
    if marker.exists() and (output/'training_sources.json').exists():
        study.previous.previous.verify(json.loads((output/'training_sources.json').read_text())); return json.loads(marker.read_text())
    if not (output/'collection/complete.json').exists(): raise ValueError('Complete supplemental labels required before final registry')
    study.previous.previous.verify(json.loads((output/'collection/complete.json').read_text())['sources'])
    prepare_random()
    # A secondary sensitivity masks unverified auxiliary supervision only, not labels or objects.
    original = output/'semantic_matrices/nova787.csv'; sensitivity = output/'semantic_matrices/nova787_verified_aux.csv'
    if not sensitivity.exists():
        with sensitivity.open('xb') as handle: handle.write(original.read_bytes())
    families = ['human350', 'v6350', 'human277', 'v5277', 'v6277', 'random277', 'nova277',
        'nova787', 'nova787_matched_vocab', 'nova787_verified_aux']
    encoders = []; contexts = []; diag = []
    historical = pd.read_csv(output/'objects/historical293.csv')
    restricted = pd.read_csv(output/'objects/restricted228.csv')
    matched = pd.read_csv(output/'objects/matched277.csv')
    fullnova = pd.read_csv(output/'objects/nova787.csv')
    matched_names = display_names(matched)
    fullnames = ['NOVA:'+str(i)+':'+str(n) for i, n in zip(fullnova.object_id, fullnova.original_nova_name)]
    originalnames = dict(zip(matched.original_index, matched_names))
    for row in fullnova.dropna(subset=['verified_original_index']).itertuples():
        fullnames[row.nova_index] = originalnames[int(row.verified_original_index)]
    if len(set(fullnames)) != 787: raise ValueError('Full NOVA display names collide')
    lookup = {int(r.verified_original_index): int(r.nova_index) for r in fullnova.dropna(subset=['verified_original_index']).itertuples()}
    contextdir = output/'contexts'; contextdir.mkdir(exist_ok=True)
    for condition in families:
        dataset, matrix, labels, auxiliary = dataset_for(condition)
        auxpath = output/'objects'/f'{condition}_training_aux.csv'; auxiliary.to_csv(auxpath, index=False)
        # Full feature-vocabulary control restricts context vocabulary too, so comparisons are interpretable.
        if condition.endswith('350'):
            roster = pd.read_csv(output/'objects/original350.csv')
            domains = [('restricted293', historical.original_index.tolist(), historical.current_object.tolist()),
                ('expanded350', list(range(350)), roster.display_name.tolist())]
        elif condition.startswith('nova787'):
            domains = [('restricted228', [lookup[int(i)] for i in restricted.original_index], restricted.current_object.tolist())]
            if condition != 'nova787_verified_aux': domains += [('intersection277', [lookup[int(i)] for i in matched.original_index], matched_names)]
            if condition == 'nova787': domains += [('expanded787', list(range(787)), fullnames)]
        else:
            domains = [('restricted228', restricted.matched_index.tolist(), restricted.current_object.tolist()),
                ('expanded277', list(range(277)), matched_names)]
        for seed in range(4):
            eid = f'{condition}_seed{seed}'; candidate = _semantic_candidate(condition, seed, dataset)
            path = candidate['checkpoint'] if candidate else str(output/'stage1'/condition/f'seed_{seed}/epoch_040/model.pt')
            encoders.append(dict(id=eid, condition=condition, seed=seed, matrix=str(output/'semantic_matrices'/f'{condition}.csv'),
                feature_matrix_sha256=matrix_sha256(matrix), object_ids=dataset.object_ids, feature_ids=dataset.feature_ids,
                task_label_sha256=io.sha(output/'task_labels'/('nova787.csv' if condition.startswith('nova787') else f'{condition}.csv')),
                auxiliary_target_sha256=io.sha(auxpath), target_sha256=study.encoder_fingerprint(dataset),
                settings=study.config()['isc'], checkpoint=path, reuse=candidate,
                signature=io.digest(dict(target=study.encoder_fingerprint(dataset), seed=seed, settings=study.config()['isc'], objects=dataset.object_ids, features=dataset.feature_ids))))
        for minimum in [4, 1]:
            plans = []
            for name, indices, names in domains:
                context = study.contexts(matrix, indices, names, minimum); plans.append((name, indices, context))
            # Lock expanded features to restricted vocabularies without reapplying a prevalence threshold.
            if len(plans) > 1:
                name, indices, _ = plans[-1]
                for restricted_name, _, reference in list(plans[:-1]):
                    locked = study.contexts(matrix, indices, domains[-1][2], minimum, reference.columns.tolist())
                    plans.append((name+'_locked_to_'+restricted_name, indices, locked))
            for domain, indices, context in plans:
                cid = f'{condition}_{domain}_min{minimum}'; path = contextdir/f'{cid}.csv'; context.to_csv(path)
                diagnostic = context_diagnostics(context); diag.append(dict(condition=cid, **diagnostic))
                for seed in range(4):
                    reuse = None
                    if condition == 'v6350' and domain == 'restricted293':
                        reuse = study.previous.previous.locations()[0]/'stage2'/f'v6_k10_min{minimum}'/f'seed_{seed}/checkpoint.pt'
                    if condition == 'nova277' and domain == 'restricted228':
                        reuse = study.ROOT/'artifacts/nova_only_20261208_v2/stage2'/f'nova_min{minimum}'/f'seed_{seed}/checkpoint.pt'
                    if reuse:
                        saved = torch.load(reuse, map_location='cpu', weights_only=False)
                        from .transfer_embeddings import SETTINGS
                        if saved['matrix_sha256'] != matrix_sha256(context) or saved['object_names'] != context.index.tolist() or saved['task_names'] != context.columns.tolist() or saved['training_parameters'] != SETTINGS or saved['seed'] != seed or saved['epoch'] != 400:
                            raise ValueError('Historical ISC-CI reuse identity/settings differ')
                        encoder = next(e for e in encoders if e['id'] == f'{condition}_seed{seed}')
                        from summarize_isc_training import hub
                        values = hub(torch.load(encoder['checkpoint'], weights_only=True, map_location='cpu'))[indices]
                        if not torch.equal(saved['state_dict']['input_to_independent.weight'], torch.cat([torch.from_numpy(values), torch.zeros(1, 64)])):
                            raise ValueError('Historical ISC-CI embedding differs')
                    contexts.append(dict(id=cid+f'_seed{seed}', condition=cid, encoder_id=f'{condition}_seed{seed}', seed=seed,
                        matrix=str(path), matrix_sha256=matrix_sha256(context), object_names=context.index.tolist(),
                        feature_ids=context.columns.tolist(), encoder_indices=indices, domain=domain, minimum=minimum,
                        checkpoint=str(reuse) if reuse else str(output/'stage2'/cid/f'seed_{seed}/checkpoint.pt'),
                        reuse=dict(checkpoint=str(reuse), checkpoint_sha256=io.sha(reuse)) if reuse else None,
                        settings=study.config()['iscci'], signature=io.digest(dict(encoder=f'{condition}_seed{seed}',
                            matrix=matrix_sha256(context), seed=seed, settings=study.config()['iscci']))))
    encoders = deduplicate(encoders); contexts = deduplicate(contexts)
    record = dict(version=study.config()['version'], encoders=encoders, contexts=contexts,
        counts=dict(isc_total=len(encoders), isc_reused=sum(bool(e['reuse']) for e in encoders),
            isc_new=sum(not e['reuse'] for e in encoders), iscci_total=len(contexts),
            iscci_reused=sum(bool(e['reuse']) for e in contexts), iscci_new=sum(not e['reuse'] for e in contexts),
            control_adaptations_total=3*len(encoders), control_adaptations_reused=24,
            control_adaptations_new=3*(len(encoders)-8)),
        original_replication='Reuse A0/A1/A2 checkpoint/prediction references from nova_only_comparisons_20261208_v2; no retraining',
        uncertainty='Four paired training seeds; one constrained randomized matrix',
        auxiliary_policy='All numeric primary labels, automatic category-aware extension. Verified-only supervision is a separate sensitivity, no objects excluded.')
    io.freeze(marker, record); io.freeze(output/'context_diagnostics.json', diag)
    summary = pd.DataFrame([dict(stage=stage, condition=e['condition'], seed=e['seed'], reused=bool(e['reuse']), objects=len(e.get('object_names', e.get('object_ids', []))),
        features=len(e['feature_ids']), checkpoint=e['checkpoint']) for stage, rows in [('ISC', encoders), ('ISC-CI', contexts)] for e in rows])
    summary.to_csv(report/'experiment_registry.csv', index=False)
    sources = [Path(__file__), study.CONFIG, output/'core_sources.json', output/'collection/complete.json', output/'registry.json',
        output/'matched_random.json', study.ROOT/'semantic_retraining/nova_training.py',
        study.ROOT/'semantic_retraining/capacity_exposure.py', study.ROOT/'iscci_validation/modeling.py',
        study.ROOT/'iscci_validation/training.py', study.ROOT/'semantic_retraining/rare_feature_sensitivity.py']
    sources += list((output/'semantic_matrices').glob('*.csv'))+list((output/'task_labels').glob('*.csv'))+list(contextdir.glob('*.csv'))+list((output/'objects').glob('*.csv'))
    sources += [study.previous.previous.SOURCE/p for p in ['models.py', 'data.py', 'utils.py']]
    io.freeze(output/'training_sources.json', {str(p): io.sha(p) for p in sources})
    io.freeze(report/'fit_counts_before_training.json', record['counts'])
    print(json.dumps(record['counts']), flush=True)
    return record


if __name__ == '__main__': prepare()
