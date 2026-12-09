"""Phase0 identity/provenance registry for fixed semantic environments."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as io
from . import unified_expansion as previous
from . import characterization_metrics as metrics

ROOT = previous.ROOT
CONFIG = ROOT/'configs/semantic_characterization.json'
SPEC = ROOT.parent/'docs/iscci_semantic_retraining/experiment_1_1/SCIENTIFIC_SPECIFICATION.md'


def config(): return json.loads(CONFIG.read_text())


def locations():
    cfg = config(); return ROOT/cfg['output_directory'], ROOT/cfg['report_directory']


def project(frame, names):
    if len(set(names)) != len(names) or not set(names) <= set(frame.index) or not frame.index.is_unique:
        raise ValueError('Unique verified identities required; no row imputation')
    result = frame.loc[names].copy(); metrics.binary_matrix(result.values)
    return result


def content_groups(task, original_numeric=False):
    if original_numeric: return ['unknown_original_numeric']
    if pd.isna(task): return ['unknown']
    task = int(task); groups = []
    if task in list(range(6, 15))+[29]: groups.append('physical')
    if task in [0, 1, 2, 3]: groups.append('taxonomic')
    if task in [21, 24, 27]: groups.append('functional')
    if task == 5: groups.append('behavioral')
    if task in range(21, 33): groups.append('situational')
    if task in [15, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32]: groups.append('relational')
    return groups or ['abstract_evaluative']


def _labels(path):
    frame = pd.read_csv(path)
    if 'feature_id' not in frame: frame = frame.rename(columns={'index': 'feature_id'})
    return frame.set_index('feature_id')


def source_inputs():
    base, _ = previous.locations(); original = previous.previous.previous
    matched = pd.read_csv(base/'objects/matched277.csv'); common = pd.read_csv(base/'objects/restricted228.csv')
    objects = pd.read_csv(base/'objects/original350.csv'); nova_objects = pd.read_csv(base/'objects/nova787.csv')
    canonical = dict(zip(objects.object_index, objects.object_id)); detailed = dict(zip(objects.object_id, objects.category))
    names = dict(zip(objects.object_id, objects.display_name))
    sources = {}; source_paths = [CONFIG, SPEC, base/'registry.json', base/'pipeline_status.json', base/'matched_random.json']
    for env, file, kind in [('human_isc', 'human350', 'human_applicability'), ('v5', 'v5350', 'LLM_generated_NLI_consolidated_source_only'),
            ('v6', 'v6350', 'LLM_generated_and_K10_verified_partial_completion'), ('random_v6', 'random277', 'deliberately_randomized_assignments'),
            ('nova277', 'nova277', 'published_LLM_verified_not_all_cells_human_verified')]:
        path = base/'semantic_matrices'/f'{file}.csv'; frame = pd.read_csv(path, index_col=0).astype(np.int8)
        labels_path = base/'task_labels'/f'{file}.csv'; labels = _labels(labels_path)
        sources[env] = dict(frame=frame, labels=labels, kind=kind, path=path,
            categories=[detailed.get(i) for i in frame.index], names=[names.get(i, str(i)) for i in frame.index],
            original_numeric=env == 'human_isc')
        source_paths += [path, labels_path]
    # Recreate only omitted all-zero random columns, justified by the saved exact-margin control.
    v6_277 = project(sources['v6']['frame'], matched.object_id.tolist())
    random = sources['random_v6']['frame']
    missing = set(v6_277.columns)-set(random.columns)
    if any(v6_277[f].sum() != 0 for f in missing): raise ValueError('Cannot reconstruct nonempty missing random column')
    random = random.reindex(columns=v6_277.columns, fill_value=0)
    if not np.array_equal(random.sum(0), v6_277.sum(0)) or not np.array_equal(random.sum(1), v6_277.sum(1)):
        raise ValueError('Saved matched random margins no longer match V6')
    sources['random_v6']['frame'] = random
    sources['random_v6']['labels'] = sources['v6']['labels']
    catalog_path = base/'nova_feature_inventory_all.csv'; catalog = pd.read_csv(catalog_path)
    public_path = previous.previous.NOVA
    nova = previous.previous.load_nova().copy(); nova.columns = catalog.feature_id.tolist(); nova.index = nova_objects.object_id
    index_to_original = {int(r.nova_index): canonical[int(r.verified_original_index)] for r in nova_objects.dropna(subset=['verified_original_index']).itertuples()}
    labels_path = base/'task_labels/nova787.csv'
    sources['nova787'] = dict(frame=nova, labels=_labels(labels_path), kind='published_LLM_verified_not_all_cells_human_verified',
        path=public_path, categories=[detailed.get(index_to_original.get(i)) for i in range(len(nova))],
        names=nova_objects.original_nova_name.tolist(), original_numeric=False)
    source_paths += [public_path, catalog_path, labels_path]
    human_path = original.PARENT/'data_matrices/human.csv'; human = pd.read_csv(human_path, index_col=0).astype(np.int8)
    projection = pd.read_csv(base/'objects/historical293.csv')
    if human.index.tolist() != projection.current_object.tolist(): raise ValueError('Original human context projection differs')
    raw_counts_path = original.UPSTREAM/'data/leuven_dataset/leuven_combined_features_consolidated.csv'
    raw_counts = pd.read_csv(raw_counts_path, index_col=0, encoding='ISO-8859-1').loc[human.index]
    reference = raw_counts.gt(3).astype(np.int8); reference = reference.loc[:, reference.sum(0).ge(4)]
    pd.testing.assert_frame_equal(human, reference.loc[:, human.columns], check_names=False)
    if set(reference.columns) != set(human.columns): raise ValueError('Human context eligibility changed')
    # Reuse existing exact-description labels only; original numeric tasks have no verified name dictionary.
    cache_path = original.PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/classify/task_labels.csv'
    cached = pd.read_csv(cache_path); reused = previous.previous.reuse_labels(
        pd.DataFrame(dict(feature_id=human.columns, description=human.columns)), cached).set_index('feature_id')
    reused['provenance'] = 'Exact existing automated description label, not original human feature typing'
    sources['human_context'] = dict(frame=human, labels=reused, kind='human_applicability_rating_gt3_original_eligible4', path=human_path,
        categories=[objects.iloc[int(r.original_index)].category if r.independently_verified else None for r in projection.itertuples()],
        names=human.index.tolist(), original_numeric=False)
    source_paths += [human_path, raw_counts_path, cache_path]
    source_paths += list((base/'objects').glob('*.csv'))
    return sources, matched, common, nova_objects, source_paths


def prepare():
    output, report = locations(); output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    marker = output/'phase0_registry.json'
    if marker.exists():
        previous.previous.previous.verify(json.loads((output/'source_hashes.json').read_text())); return json.loads(marker.read_text())
    state = json.loads((previous.locations()[0]/'pipeline_status.json').read_text())
    if not state.get('evaluation_complete'): raise ValueError('Completed unified reference required')
    sources, matched, common, nova_objects, source_paths = source_inputs()
    known_nova = {int(r.verified_original_index): r.object_id for r in nova_objects.dropna(subset=['verified_original_index']).itertuples()}
    common_objects = matched.iloc[common.matched_index.to_numpy(int)].copy(); common_objects['display_name'] = common.current_object.values
    common_objects.to_csv(output/'objects_common228.csv', index=False); matched.to_csv(output/'objects_matched277.csv', index=False)
    plans = []; seen = {}; unavailable = []
    for env, source in sources.items():
        for domain in ['common228', 'matched277', 'full']:
            if env == 'human_context' and domain == 'matched277':
                unavailable.append(dict(environment=env, domain=domain, reason='Original context norms do not cover all277verified original objects')); continue
            target = common_objects if domain == 'common228' else matched
            if domain == 'full':
                frame = source['frame'].copy(); categories = source['categories']; names = source['names']
            elif env == 'human_context':
                frame = project(source['frame'], common.current_object.tolist()); frame.index = common_objects.object_id
                categories = common_objects.category.tolist(); names = common.current_object.tolist()
            elif env == 'nova787':
                keys = [known_nova[int(i)] for i in target.original_index]
                frame = project(source['frame'], keys); frame.index = target.object_id
                categories = target.category.tolist(); names = target.display_name.tolist()
            else:
                frame = project(source['frame'], target.object_id.tolist()); categories = target.category.tolist(); names = target.display_name.tolist()
            if len(set(frame.index)) != len(frame): raise ValueError('Analysis row identity collision')
            frame = frame.loc[:, sorted(frame.columns)]
            x = metrics.binary_matrix(frame.values); active = frame.loc[:, frame.sum(0).gt(0)]
            digest = hashlib.sha256(active.to_csv().encode()+json.dumps(categories).encode()).hexdigest()
            ident = env+'__'+domain; alias = seen.get(digest); seen.setdefault(digest, ident)
            folder = output/'views'/ident; folder.mkdir(parents=True, exist_ok=True)
            frame.to_csv(folder/'matrix.csv')
            pd.DataFrame(dict(object_id=frame.index, name=names, category=categories)).to_csv(folder/'objects.csv', index=False)
            content = source['labels'].reindex(frame.columns).copy(); content.index.name = 'feature_id'
            content['original_numeric_no_verified_dictionary'] = source['original_numeric']
            content['groups_json'] = [json.dumps(content_groups(t, source['original_numeric'])) for t in content.task_id]
            content.to_csv(folder/'content_labels.csv')
            plan = dict(id=ident, environment=env, domain=domain, source_path=str(source['path']),
                matrix=str(folder/'matrix.csv'), objects=str(folder/'objects.csv'), content=str(folder/'content_labels.csv'),
                objects_count=len(frame), source_features=frame.shape[1], active_features=active.shape[1],
                eligible4=int(frame.sum(0).ge(4).sum()), known_category_objects=int(pd.Series(categories).notna().sum()),
                assignment_provenance=source['kind'], active_matrix_hash=digest, reuse_analysis=alias)
            plans.append(plan)
    original_common = next(p for p in plans if p['id'] == 'human_context__common228')
    legacy = pd.read_csv(previous.previous.locations()[0]/'contexts/human_min4.csv', index_col=0)
    actual = pd.read_csv(original_common['matrix'], index_col=0); actual = actual.loc[:, actual.sum(0).ge(4)]
    if actual.shape[1] != 325 or set(actual.columns) != set(legacy.columns): raise ValueError('Expected original common-domain325contexts not verified')
    base, old_report = previous.locations(); existing = json.loads((base/'registry.json').read_text())
    exposure = []
    for c in existing['contexts']:
        if c['seed'] != 0: continue
        f = len(c['feature_ids']); exposure.append(dict(condition=c['condition'], objects=len(c['object_names']), features=f,
            minimum=c['minimum'], domain=c['domain'], episodes=409600, episodes_per_feature=409600/f,
            source_matrix=c['matrix'], matrix_sha256=c['matrix_sha256']))
    for m in [4, 1]:
        path = (previous.previous.previous.PARENT if m == 4 else previous.previous.previous.RARE)/'data_matrices/human.csv'
        frame = pd.read_csv(path, index_col=0); f = frame.shape[1]
        exposure.append(dict(condition=f'historical_human_min{m}', objects=len(frame), features=f, minimum=m,
            domain='historical293', episodes=409600, episodes_per_feature=409600/f, source_matrix=str(path)))
        source_paths.append(path)
    pd.DataFrame(exposure).to_csv(report/'actual_training_inventory_exposure.csv', index=False)
    record = dict(version=config()['version'], reference_commit=config()['reference_commit'], views=plans,
        unavailable=unavailable, named_feature_sources=7, independent_environment_draws_not_claimed=True, randomized_matrix_realizations=1,
        new_cognitive_fits=0, provider_calls=0, next_experiments_authorized=False,
        original_context_common_eligible=original_common['eligible4'], common_objects=228, matched_objects=277)
    io.freeze(marker, record)
    shutil.copy2(SPEC, report/'SCIENTIFIC_SPECIFICATION.md')
    review = output/'source_review'; review.mkdir(exist_ok=True)
    theory = ROOT.parent/'Semantic_Cognition_Theory_Note.docx'
    with zipfile.ZipFile(theory) as archive: xml = ET.fromstring(archive.read('word/document.xml'))
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    text = '\n'.join(''.join(t.text or '' for t in p.findall('.//w:t', ns)) for p in xml.findall('.//w:p', ns))
    with (review/'provided_theory_note.txt').open('x') as handle: handle.write(text)
    source_paths += [ROOT.parent/'mega_prd.md', theory, ROOT.parent/'deep-research-report (7).md', Path(__file__), CONFIG, SPEC,
        ROOT.parent/'ISCCI_2026Jan_ArXiv.pdf', ROOT/'artifacts/isc_cleanroom_20261122_v1/publication/princeton_revised_manuscript.pdf']
    # Freeze existing behavior/representation tables and original trials, not new model evaluations.
    source_paths += list((base/'evaluation_plan/common').glob('*.csv'))
    source_paths += [old_report/p for p in ['statistics/summary.csv', 'statistics/paired_contrasts.csv',
        'behavior/common_per_seed.csv', 'constant_response_baselines.csv', 'representations/raw_and_hub_geometry.csv',
        'representations/original_triplet_statistics.csv', 'controls/summary.csv', 'representations/context_dependent_geometry.csv']]
    source_paths += list((output/'views').glob('*/*.csv'))
    io.freeze(output/'source_hashes.json', {str(p): io.sha(p) for p in source_paths})
    io.freeze(report/'phase0_registry.json', record)
    print(json.dumps(dict(stage='phase0', views=len(plans), unique_analyses=len(seen), eligible_original_contexts=325, no_training=True)), flush=True)
    return record


if __name__ == '__main__': prepare()
