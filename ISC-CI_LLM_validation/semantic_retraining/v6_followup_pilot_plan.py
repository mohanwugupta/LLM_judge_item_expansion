"""Freeze Experiment7 sampling/prompts/costs only; deliberately no API client."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import v6_followup as study


def prepare_plan():
    directory = study.REPORT / 'experiment7_plan_only'
    if study.complete(directory): return
    matrices, objects, labels, _ = study.inputs()
    base = matrices['v5_nli'].to_numpy(bool)
    prevalence = base.sum(0)
    labels['prevalence'] = prevalence
    labels['group'] = labels.task_id.map(study.grouped_feature_ids)
    labels['prevalence_bin'] = np.where(prevalence == 1, '1', np.where(prevalence < 4, '2-3', np.where(prevalence < 10, '4-9', '10+')))
    labels['stratum'] = labels.prevalence_bin + ':' + labels.group
    sample = study.stratified_feature_sample(labels, 100, study.SEED)
    sample.to_csv(directory / 'frozen_feature_sample.csv', index=False)
    feasible = study.ROOT / 'artifacts/semantic_retraining_v6_feasibility_20261208_v2'
    k10 = np.load(feasible / 'bidirectional_nli/candidate_pairs_name_category_k10.npz')
    k20 = np.load(feasible / 'bidirectional_nli/candidate_pairs_name_category_k20.npz')
    decode = lambda z: np.unpackbits(z['packed'], axis=1)[:, :int(z['shape'][1])].astype(bool)
    ten, twenty = decode(k10), decode(k20)
    if (ten & ~twenty).any() or (base & ten).any(): raise ValueError('Candidate mask nesting failed')
    np.savez_compressed(directory / 'frozen_neighbor_masks.npz', k10=ten, k20=twenty, source_positive=base)
    from v6_completion_feasibility import TokenPlanner, payload, response_schema, forecast
    from leuven_expansion.hosted_support.io import canonical
    cfg = json.loads((study.ROOT / 'configs/v6_completion_feasibility.json').read_text())
    settings = json.loads((study.prior.PROJECT / cfg['cost_source']).read_text())
    prompt_objects = json.loads((feasible / 'prompt_objects.json').read_text())
    planner = TokenPlanner(settings, cfg, prompt_objects)
    units = []; plans = []; association_rows = []
    lookup = {feature: j for j, feature in enumerate(matrices['v5_nli'].columns)}
    for feature_number, feature in enumerate(sample.itertuples()):
        index = lookup[feature.feature_id]
        for i, obj in enumerate(prompt_objects):
            association_rows.append(dict(feature_id=feature.feature_id, object_id=obj['id'],
                stratum=feature.stratum, inclusion_probability=feature.inclusion_probability,
                source_positive=bool(base[i, index]), k10=bool(ten[i, index]), k20=bool(twenty[i, index]),
                region='source' if base[i, index] else 'k10' if ten[i, index] else 'k20_minus_k10' if twenty[i, index] else 'outside_k20'))
        configurations = [('main', 50, np.arange(350))]
        if feature_number < 4:
            for batch in [25, 50]:
                for order in ['forward', 'reverse']:
                    indices = np.arange(100) if order == 'forward' else np.arange(99, -1, -1)
                    configurations.append((f'check_{batch}_{order}', batch, indices))
        for check, batch, indices in configurations:
            for offset in range(0, len(indices), batch):
                selected = indices[offset:offset+batch].tolist()
                template = planner.template('B', tuple(selected), len(selected), 1)
                user = dict(feature=feature.description, objects=[prompt_objects[i] for i in selected])
                ids = [prompt_objects[i]['id'] for i in selected]
                body = payload(settings, 'B', user, ids, template['cap'])
                dummy = dict(judgments=[dict(id=key, status='uncertain') for key in ids])
                adj = payload(settings, 'B', user, ids, template['cap'], [dummy])
                from leuven_expansion.hosted_support.token_accounting import count_payload
                plans.append(dict(cells=len(ids), input_tokens=planner.tokens(canonical(body))+settings['token_counting']['framing_margin_tokens'],
                    output_tokens=template['output_tokens'], output_cap=template['cap'],
                    input_bound=count_payload(body, settings)['input_token_bound'],
                    adj_input_tokens=planner.tokens(canonical(adj))+settings['token_counting']['framing_margin_tokens'],
                    adj_input_bound=count_payload(adj, settings)['input_token_bound']))
                units.append(dict(key=f'{feature.feature_id}:{check}:{offset:03d}', feature_id=feature.feature_id,
                    check=check, object_ids=ids, payload=body))
    table = pd.DataFrame(plans); table.to_csv(directory / 'per_request_token_forecast.csv', index=False)
    cost = forecast(table, 1, settings['prices'], cfg['uncertain_or_disputed_cell_fraction'], cfg['retry_fraction'])
    cost.update(unique_associations=35000, repeated_sensitivity_associations=int(table.cells.sum()-35000),
        production_authorized=False, initial_judges=1,
        upper_policy='All requests adjudicated and every primary/adjudication retried once; byte-based input and output-cap reservations.',
        pricing='Reused prior frozen ledger pricing, not newly provider-verified. Surrogate token expectation; provider billed tokens unknown.',
        budget_policy='No new run ID or spending authorization established. Existing transactional ledger unchanged. Revised authorization required before any dispatch.')
    study.prior.io.freeze(directory / 'budget_forecast.json', cost)
    study.prior.io.freeze(directory / 'requests.json', units)
    study.prior.io.freeze(directory / 'example_response_schema.json', response_schema(units[0]['object_ids']))
    pd.DataFrame(association_rows).to_csv(directory / 'sampled_association_regions.csv.gz', index=False)
    study.prior.io.freeze(directory / 'protocol.json', dict(
        sample_seed=study.SEED, sampled_features=100, stratification='Original V5 prevalence bin x fixed provisional task group; equal allocation with exact inclusion probabilities',
        masks_frozen_before_judgments=True, source_inventory='V5-NLI 12715 features / original350 objects',
        batch_check='First4 sampled features x first100 original objects; batches25/50 and forward/reverse orders; no outcome-based selection',
        scale_gate='Run batch/order sensitivity checks before main collection; report discrepancies, never silently pool omitted IDs as negatives',
        overlap='All existing K10 cells among sampled features provide prespecified object-first/feature-first consistency comparisons',
        analysis='Survey weights 1/inclusion_probability for population cell totals by region; feature-cluster bootstrap; proxy-relative missed-positive recall only',
        complete_parser='Reuse v6_completion_feasibility.validate_response; exact requested ID set and explicit positive/negative/uncertain per cell',
        ledger='Reuse ScopedJournal reserve-before-dispatch, run cap, uncertainty reservation, immutable receipts; no paid transport implemented in this plan',
        production_authorized=False))
    (directory / 'RESULTS.md').write_text('# Feature-first plan: NOT collected\n\n' + json.dumps(cost, indent=2) + '\n\n'
        'The100-feature inclusion probabilities and all35000 association regions are frozen. '
        'Prompt/schema, neighbor masks, order/batch checks and per-request costs are saved. '
        'No production calls or new ledger entries were made; separate budget authorization is required.\n')
    study.save_manifest(directory, [Path(__file__), study.ROOT / 'configs/v6_feature_first_prompt.txt',
        study.ROOT / 'configs/v6_adjudication_prompt.txt', study.prior.PROJECT / cfg['cost_source']])
