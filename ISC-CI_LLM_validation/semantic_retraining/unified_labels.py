"""Frozen supplemental NOVA label plans, original-compatible auxiliary extension."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from leuven_expansion.hosted_support.clients import build_payload
from leuven_expansion.hosted_support.io import canonical
from . import unified_expansion as study
from .nova_classification import classification_payload

PROMPT = study.ROOT/'configs/unified_auxiliary_prompt.txt'


def auxiliary_schema(ids):
    fields = dict(object_id=dict(type='string', enum=ids),
        category_label=dict(type='integer', minimum=0, maximum=2), size_label=dict(type='integer', minimum=0, maximum=1),
        category_uncertain=dict(type='boolean'), size_uncertain=dict(type='boolean'),
        confidence=dict(type='number', minimum=0, maximum=1), inferred_meaning=dict(type='string', minLength=1),
        anchor_ids=dict(type='array', items=dict(type='string'), maxItems=4, uniqueItems=True),
        evidence_feature_ids=dict(type='array', items=dict(type='string'), maxItems=8, uniqueItems=True),
        explanation=dict(type='string', minLength=1))
    item = dict(type='object', additionalProperties=False, required=list(fields), properties=fields)
    return dict(type='object', additionalProperties=False, required=['labels'], properties=dict(
        labels=dict(type='array', minItems=len(ids), maxItems=len(ids), items=item)))


def auxiliary_payload(unit, anchors, cfg, prior=None):
    rendered = []
    for obj in unit['objects']:
        rendered.append(dict(object_id=obj['object_id'], name=obj['original_nova_name'],
            feature_profile=[dict(id=f'p{i:02d}', description=f['description']) for i, f in enumerate(obj['source_features'])]))
    data = dict(original_examples=anchors, objects=rendered)
    if prior is not None: data['initial_labels_to_adjudicate'] = prior
    instruction = PROMPT.read_text()
    if prior is not None: instruction += '\nIndependently adjudicate the uncertain initial assignments. Return complete final numeric labels; preserve honest uncertainty and explain your final decision.'
    body = build_payload({**cfg, 'max_output_tokens': 4096}, system=instruction,
        user=json.dumps(data), schema=auxiliary_schema([o['object_id'] for o in unit['objects']]), seed=0, temperature=0)
    body['service_tier'] = 'default'
    return body


def validate_auxiliary(response, unit, anchors):
    import jsonschema
    try: jsonschema.validate(response, auxiliary_schema([o['object_id'] for o in unit['objects']]))
    except jsonschema.ValidationError as error: raise ValueError('Invalid auxiliary schema') from error
    rows = response['labels']; objects = {o['object_id']: o for o in unit['objects']}
    if len({r['object_id'] for r in rows}) != len(objects): raise ValueError('Duplicate/missing auxiliary object IDs')
    for record in rows:
        allowed = {f'p{i:02d}' for i in range(len(objects[record['object_id']]['source_features']))}
        if not set(record['evidence_feature_ids']) <= allowed or not set(record['anchor_ids']) <= set(anchors):
            raise ValueError('Auxiliary evidence was not supplied for this object')
    return {r['object_id']: r for r in rows}


def combine_auxiliary(initial, second=None, error=None):
    final = second or initial
    return dict(final, initial_size_label=initial['size_label'], initial_category_label=initial['category_label'],
        size_uncertain=bool(initial['size_uncertain'] or final['size_uncertain'] or initial['size_label'] != final['size_label'] or error),
        category_uncertain=bool(initial['category_uncertain'] or final['category_uncertain'] or initial['category_label'] != final['category_label'] or error),
        initial_explanation=initial['explanation'], adjudication_explanation=second['explanation'] if second else None,
        adjudication_performed=second is not None, adjudication_error=error,
        automated=True, source_verified=False, human_validated=False,
        provenance='category_aware_automated_extension_of_original_ISC_auxiliary_convention')


def prepare():
    study.prepare_core(); output, report = study.locations(); destination = output/'label_plan'
    marker = destination/'manifest.json'
    if marker.exists(): study.previous.followup.complete(destination); return
    destination.mkdir(exist_ok=True)
    from leuven_expansion import stage1_collection as original
    unresolved = pd.read_csv(output/'task_labels/nova_unresolved.csv')
    feature_units = list(original.classification_units(unresolved.to_dict('records'), 8))
    for unit in feature_units: unit['key'] = 'features:'+unit['key']
    profiles = json.loads((output/'objects/nova787_aux_profiles.json').read_text())
    auxiliary_units = [dict(key='auxiliary:'+original.digest(profiles[start:start+8]), objects=profiles[start:start+8])
        for start in range(0, len(profiles), 8)]
    metadata = pd.read_csv(output/'objects/original350.csv')
    labels = pd.read_csv(output/'objects/original350_aux.csv').set_index('object_id')
    joined = metadata.join(labels[['size_label', 'category_label']], on='object_id')
    selected = []
    for _, part in joined.groupby(['category', 'size_label']): selected.append(part.sample(min(4, len(part)), random_state=study.config()['analysis_seed']))
    exceptions = joined[joined.original_name.isin(['orca', 'whale', 'cello', 'trombone', 'saxophone', 'alligator', 'tortoise', 'falcon'])]
    anchors = pd.concat(selected+[exceptions]).drop_duplicates('object_id').sort_values('object_index')
    anchors = anchors[['object_id', 'original_name', 'category', 'size_label', 'category_label']].rename(columns={'original_name': 'name'}).to_dict('records')
    cfg_path = study.previous.previous.V6/'collection_config.json'; cfg = json.loads(cfg_path.read_text())
    sys.path.append('/private/tmp/iscci-v5-deps-20261207')
    from transformers import AutoTokenizer
    tokenizer_cfg = json.loads((study.ROOT/'configs/v5_semantic_feasibility.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(Path(tokenizer_cfg['surrogate_tokenizer']).expanduser(), local_files_only=True)
    def tokens(payload): return len(tokenizer.encode(canonical(payload), add_special_tokens=False))+cfg['token_counting']['framing_margin_tokens']
    prior_forecast = pd.read_csv(study.previous.locations()[1]/'classification_feasibility/request_token_forecast.csv')
    feature_output = float(prior_forecast.expected_output_tokens.median())
    rows = []; bodies = []
    input_rate = cfg['prices']['accounted_input_upper_rate_per_million']/1e6; output_rate = cfg['prices']['output_per_million']/1e6
    for kind, units in [('features', feature_units), ('auxiliary', auxiliary_units)]:
        for unit in units:
            body = classification_payload(unit, cfg) if kind == 'features' else auxiliary_payload(unit, anchors, cfg)
            expected_out = feature_output if kind == 'features' else 256*len(unit['objects'])+128
            count = tokens(body)
            if count > cfg['max_input_tokens']: raise ValueError('Proposed request exceeds input admission ceiling')
            quote = count*input_rate+expected_out*output_rate
            size = len(unit['features' if kind == 'features' else 'objects'])
            rows.append(dict(kind=kind, unit_key=unit['key'], items=size, surrogate_input_tokens=count,
                expected_output_tokens=expected_out, output_cap=body['max_output_tokens'], expected_initial_usd=quote))
            bodies.append(dict(kind=kind, key=unit['key'], payload=body))
    table = pd.DataFrame(rows); table.to_csv(destination/'request_token_forecast.csv', index=False)
    cap = cfg['max_input_tokens']; total_upper = 0; forecast = []
    for kind, units, single_count, out_cap in [('features', feature_units, len(unresolved), 2048), ('auxiliary', auxiliary_units, len(profiles), 4096)]:
        batch_upper = len(units)*4*(cap*input_rate+out_cap*output_rate)
        fallback_upper = single_count*2*(cap*input_rate+out_cap*output_rate)
        expected = float(table[table.kind.eq(kind)].expected_initial_usd.sum())*1.55*1.02
        total_upper += batch_upper+fallback_upper
        forecast.append(dict(stage=kind, items=single_count, initial_batches=len(units), expected_usd=expected,
            conservative_upper_usd=batch_upper+fallback_upper, bounded_single_item_fallback_included=True))
    estimate = dict(stages=forecast, expected_usd=sum(r['expected_usd'] for r in forecast),
        conservative_upper_usd=total_upper, authorized_run_cap_usd=20,
        upper_assumptions='All batches primary+adjudication, two attempts each; every item additionally one fallback primary and one final replacement/adjudication. Actual live provider counts reserved before dispatch. Worst-case stages are intentionally overcounted together.',
        expected_assumptions='Existing pinned surrogate tokenizer; actual prior feature-label response lengths. Auxiliary256tokens/object+128reasoning is unverified; conditional adjudication55% and retry2% are planning assumptions. No cache discounts.',
        prices=cfg['prices'], auxiliary_training_labels='All objects receive binary size and3-way category; uncertainty/provenance flags are not additional training categories',
        authorization='Latest user explicitly approved category-aware labeling and $20 for extra NOVA calls; no further architecture/duration optimization',
        no_api_calls_during_forecast=True)
    if total_upper > 20: raise ValueError('Conservative total exceeds authorized cap')
    for name, value in [('feature_units.json', feature_units), ('auxiliary_units.json', auxiliary_units), ('anchors.json', anchors),
                        ('requests.json', bodies), ('forecast.json', estimate)]: original.freeze(destination/name, value)
    original.freeze(destination/'auxiliary_decision.json', dict(approved=True,
        record='User: move forward with category-aware labeling; every object must have a final label; preserve originals, automatically adjudicate, retain uncertainty as provenance only.',
        null_labels_forbidden=True, original_verified_targets_preserved=True, source_only_auxiliary_sensitivity=True))
    study.previous.followup.save_manifest(destination, [Path(__file__), PROMPT, study.CONFIG, cfg_path,
        output/'core_sources.json', output/'task_labels/nova_unresolved.csv', output/'objects/nova787_aux_profiles.json'])
    report.mkdir(exist_ok=True)
    original.freeze(report/'label_budget_forecast.json', estimate)
    print(json.dumps(estimate), flush=True)


if __name__ == '__main__': prepare()
