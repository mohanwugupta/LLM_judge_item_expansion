"""NOVA task-label reuse and exact-payload offline cost planning; no transport."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as original
from leuven_expansion.hosted_support.clients import build_payload
from leuven_expansion.hosted_support.io import canonical
from leuven_expansion.hosted_support.token_accounting import count_payload
from . import nova_matched as study


def classification_payload(unit, settings, prior=None):
    captured = {}
    class Captured(Exception): pass
    class OfflineClient:
        def generate(self, system, user, **kwargs):
            if prior is not None:
                system += '\n' + (study.previous.PROJECT/'configs/luna_automated/classification_adjudication.txt').read_text()
                data = json.loads(user); data['initial_labels'] = prior; user = json.dumps(data)
            captured['body'] = build_payload({**settings, 'max_output_tokens': kwargs['max_tokens']},
                system=system, user=user, schema=kwargs['response_format']['json_schema']['schema'],
                seed=kwargs.get('seed'), temperature=kwargs.get('temperature', 0))
            captured['body']['service_tier'] = 'default'
            raise Captured()
    try: original.classify_one(unit, OfflineClient())
    except Captured: return captured['body']
    raise ValueError('Existing classifier did not construct a payload')


def validate_final_labels(catalog, labels):
    required = {'feature_id', 'description', 'task_id', 'uncertain', 'out_of_inventory', 'automated', 'human_validated'}
    if not required <= set(labels) or labels.feature_id.duplicated().any() or set(labels.feature_id) != set(catalog.feature_id):
        raise ValueError('Exactly one final label for every unchanged feature required')
    ordered = labels.set_index('feature_id').loc[catalog.feature_id].reset_index()
    if ordered.description.tolist() != catalog.description.tolist(): raise ValueError('Classifications changed exact feature wording')
    tasks = pd.to_numeric(ordered.task_id, errors='coerce')
    if tasks.isna().any() or not tasks.between(0, 32).all() or (tasks % 1 != 0).any(): raise ValueError('Missing/noninteger/new task IDs')
    for key in ['uncertain', 'out_of_inventory', 'automated', 'human_validated']:
        if not ordered[key].isin([True, False]).all(): raise ValueError('Explicit Boolean classification flags required')
    if not ordered.automated.all() or ordered.human_validated.any(): raise ValueError('Automated labels must not be called human-validated')
    if (ordered.out_of_inventory & ~ordered.uncertain).any(): raise ValueError('Out-of-inventory assignments require uncertainty')
    ordered['task_id'] = tasks.astype(int)
    return ordered


def forecast():
    study.prepare(); output, report = study.locations(); directory = report/'classification_feasibility'
    if (directory/'manifest.json').exists():
        study.followup.complete(directory); return
    directory.mkdir(parents=True, exist_ok=True)
    audit = pd.read_csv(output/'labels/nova_reuse_audit.csv')
    unresolved = audit[audit.reuse_status.ne('exact_reuse')][['feature_id', 'description']]
    cached_path = study.previous.PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/classify/task_labels.csv'
    cached = pd.read_csv(cached_path)
    cached[cached.description.isin(audit[audit.reuse_status.eq('exact_reuse')].description)].to_csv(directory/'exact_reused_source_records.csv', index=False)
    # Same classification batch shape, taxonomy, instruction and conditional adjudication as before.
    units = list(original.classification_units(unresolved.to_dict('records'), 8))
    settings_path = study.previous.V6/'collection_config.json'
    settings = json.loads(settings_path.read_text())
    sys.path.append('/private/tmp/iscci-v5-deps-20261207')
    from transformers import AutoTokenizer
    embedding = json.loads((study.ROOT/'configs/v5_semantic_feasibility.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(Path(embedding['surrogate_tokenizer']).expanduser(), local_files_only=True)
    def tokens(value): return len(tokenizer.encode(canonical(value), add_special_tokens=False))
    expected_flags = float(cached.adjudication_performed.mean())
    # Estimate response length from prior real final labels, not newly invented scientific labels.
    sample = cached.sample(min(512, len(cached)), random_state=study.config()['analysis_seed'])
    lengths = []
    for start in range(0, len(sample), 8):
        fields = ['feature_id', 'task_id', 'uncertain', 'out_of_inventory', 'explanation']
        lengths.append(tokens(dict(labels=sample.iloc[start:start+8][fields].to_dict('records'))))
    expected_response_tokens = min(2048, float(np.median(lengths))+256)
    bodies = []; rows = []
    for unit in units:
        body = classification_payload(unit, settings)
        # Worst-case prior serialization uses observed explanation lengths plus a generous literal placeholder.
        prior = [dict(feature_id=f['feature_id'], task_id=0, uncertain=True, out_of_inventory=True,
                      explanation='x'*512) for f in unit['features']]
        adjudication = classification_payload(unit, settings, prior)
        bodies.append(dict(key=unit['key'], feature_ids=[f['feature_id'] for f in unit['features']], payload=body))
        rows.append(dict(features=len(unit['features']), input_tokens_surrogate=tokens(body)+settings['token_counting']['framing_margin_tokens'],
            input_bound=count_payload(body, settings)['input_token_bound'], output_cap=body['max_output_tokens'],
            expected_output_tokens=expected_response_tokens*len(unit['features'])/8,
            adjudication_input_tokens_surrogate=tokens(adjudication)+settings['token_counting']['framing_margin_tokens'],
            adjudication_input_bound=count_payload(adjudication, settings)['input_token_bound']))
    table = pd.DataFrame(rows)
    table.to_csv(directory/'request_token_forecast.csv', index=False)
    rate = settings['prices']['accounted_input_upper_rate_per_million']/1e6
    out_rate = settings['prices']['output_per_million']/1e6
    base = float((table.input_tokens_surrogate*rate+table.expected_output_tokens*out_rate).sum()) if len(table) else 0
    adjud = float((table.adjudication_input_tokens_surrogate*rate+table.expected_output_tokens*out_rate).sum())*expected_flags if len(table) else 0
    # Initial and adjudication may each be replaced once. Provider-count admission remains mandatory later.
    initial_upper = np.minimum(table.input_bound, settings['max_input_tokens']) if len(table) else np.array([])
    upper = 2*float(((initial_upper+settings['max_input_tokens'])*rate+2*table.output_cap*out_rate).sum()) if len(table) else 0
    record = dict(total_nonempty_nova_features=len(audit), reusable_exact_descriptions=int(audit.reuse_status.eq('exact_reuse').sum()),
        unresolved_features=len(unresolved), conflicting_cached_labels=int(audit.reuse_status.eq('conflicting_cached_labels').sum()),
        initial_requests=len(units), expected_adjudication_feature_fraction=expected_flags,
        expected_adjudication_requests=float(len(units)*expected_flags), expected_usd=1.02*(base+adjud),
        expected_initial_usd=base, expected_adjudication_usd=adjud, expected_retry_usd=.02*(base+adjud), conservative_upper_usd=upper,
        maximum_requests=4*len(units), classification_output_cap=2048,
        conservative_note='All unresolved features adjudicated; two attempts per phase. Every adjudication input is budgeted at the full frozen16000-token live admission ceiling, not the512-character illustrative prior. Initial inputs use the smaller of byte bound and admission ceiling. Live admission reserves the actual payload before dispatch and stops at a separately authorized cap.',
        pricing=settings['prices'], pricing_verification_date='2026-12-08', pricing_source='https://developers.openai.com/api/docs/models/gpt-6-luna',
        token_assumptions='Expected tokens use existing pinned surrogate tokenizer and real cached explanation lengths plus256reasoning tokens. Byte-based bounds are not provider token counts. No cache discounts assumed.',
        paid_calls_authorized=False, ledger_mutated=False, model=settings['model_id'],
        protocol='Exact existing33-class instruction/taxonomy; batches8; adjudicate uncertain/out-of-taxonomy features; preserve disagreements and uncertainty without human review. No feature generation or applicability calls.',
        label_policy='Strict byte-for-byte description reuse only; no case normalization, negation stripping, qualifier removal or new categories.')
    original.freeze(directory/'forecast.json', record)
    original.freeze(directory/'initial_requests.json', bodies)
    original.freeze(directory/'proposed_protocol.json', dict(batch_size=8, source='Existing stage1_collection.classify_one and luna_automated.combine_labels/adjudicate_one',
        conditional_adjudication=True, preserve_uncertainty=True, original_numeric_correspondence=False,
        no_manual_review_required=True, no_budget_authorization=True))
    (directory/'RESULTS.md').write_text('# NOVA Semantic-Task Classification Feasibility\n\n'+json.dumps(record, indent=2)+'\n\n'
        'This creates no new task judgments, reservations, API requests or spending authorization. '
        'Unresolved labels are never manufactured or filled from nearest phrases. Existing uncertain exact classifications remain uncertain.\n')
    study.followup.save_manifest(directory, [Path(__file__), cached_path, settings_path, output/'labels/nova_reuse_audit.csv',
        original.ASSETS/'classifier_prompt.txt', original.ASSETS/'taxonomy_33_collection.json'])


def import_final(path):
    output, _ = study.locations(); study.prepare()
    catalog = pd.read_csv(output/'nova_feature_inventory.csv')
    final = validate_final_labels(catalog, pd.read_csv(path))
    audit = pd.read_csv(output/'labels/nova_reuse_audit.csv')
    reused = audit[audit.reuse_status.eq('exact_reuse')].set_index('feature_id')
    if not final.set_index('feature_id').loc[reused.index, 'task_id'].eq(reused.task_id).all():
        raise ValueError('Exact reused labels must not be silently revised')
    destination = output/'labels/final'; destination.mkdir(exist_ok=True)
    target = destination/'nova.csv'
    if target.exists(): raise ValueError('Final classification already exists; preserve it rather than overwrite')
    final.to_csv(target, index=False)
    original.freeze(destination/'manifest.json', dict(complete=True, features=len(final), automated=True, human_validated=False,
        source=str(Path(path).resolve()), source_sha256=original.sha(path), file_sha256=original.sha(target),
        taxonomy_sha256=original.sha(original.ASSETS/'taxonomy_33_collection.json'), uncertainty_preserved=True))
