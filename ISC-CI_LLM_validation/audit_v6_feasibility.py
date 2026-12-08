#!/usr/bin/env python3
"""Verify frozen V6 outputs and expand per-phase tokens without changing them."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import v6_completion_feasibility as core


def expanded_tokens(frame, input_rate, output_rate, retry):
    result = frame.copy()
    result['expected_total_input_tokens'] = (1+retry)*(frame.base_input_tokens+frame.expected_adjudication_input_tokens)
    result['expected_total_output_tokens'] = (1+retry)*(frame.base_output_tokens+frame.expected_adjudication_output_tokens)
    adjudication_output_cap = frame.output_token_cap_total/frame.judges
    adj = (frame.upper_adjudication_usd-adjudication_output_cap*output_rate/1e6)*1e6/input_rate
    if not np.allclose(adj, np.rint(adj), atol=1e-4, rtol=0):
        raise ValueError('Cannot exactly reconstruct byte-bound adjudication tokens')
    result['upper_adjudication_input_tokens'] = np.rint(adj).astype(np.int64)
    result['upper_total_input_tokens'] = 2*(frame.input_token_bound+result.upper_adjudication_input_tokens)
    result['upper_total_output_tokens'] = 2*(frame.output_token_cap_total+adjudication_output_cap)
    return result


def verify_packed(packed, shape, count):
    values = np.unpackbits(packed, axis=1)[:, :shape[1]].astype(bool)
    if values.shape != tuple(shape) or int(values.sum()) != count:
        raise ValueError('Packed candidate count or shape mismatch')
    return values


def run():
    cfg = json.loads(core.CONFIG.read_text()); source = core.ROOT/cfg['report_directory']; output = core.ROOT/cfg['output_directory']
    report = source.parent/(source.name+'_audit_v1'); report.mkdir(exist_ok=True)
    if (report/'manifest.json').exists():
        records = [json.loads((report/'manifest.json').read_text())]
        replay = True
    else:
        records = [json.loads((source/'manifest.json').read_text()), json.loads((source.parent/(source.name+'_review_v1')/'manifest.json').read_text())]
        replay = False
    checked = 0
    for record in records:
        for path,digest in {**record['sources'],**record['files']}.items():
            if core.previous.io.sha(Path(path)) != digest: raise ValueError('Protected V6 source/output hash mismatch')
            checked += 1
    if replay:
        print('Verified V6 audit:',checked,'hashes'); return
    settings = json.loads((core.PROJECT/cfg['cost_source']).read_text())
    frame = pd.read_csv(source/'cost_coverage.csv')
    ir = settings['prices']['accounted_input_upper_rate_per_million']; ort = settings['prices']['output_per_million']
    values = expanded_tokens(frame,ir,ort,cfg['retry_fraction'])
    if not np.allclose(values.expected_total_input_tokens*ir/1e6+values.expected_total_output_tokens*ort/1e6,values.expected_usd,atol=1e-8,rtol=0):
        raise ValueError('Expanded tokens do not reproduce expected USD')
    if not np.allclose(values.upper_total_input_tokens*ir/1e6+values.upper_total_output_tokens*ort/1e6,values.upper_usd,atol=1e-8,rtol=0):
        raise ValueError('Expanded tokens do not reproduce upper USD')
    values.to_csv(report/'cost_tokens_expanded.csv',index=False)
    category_sizes = pd.read_csv(output/'original_objects.csv').groupby('category').size().rename('objects')
    category_sizes.to_csv(report/'category_batch_sizes.csv')
    overlap = []
    a = np.load(output/'object_neighbors_name_category.npy'); b = np.load(output/'object_neighbors_name_only.npy')
    for k in cfg['neighbor_k']:
        overlap.append(dict(k=k,mean_neighbor_overlap=float(np.mean([len(set(i[:k])&set(j[:k]))/k for i,j in zip(a,b)]))))
    pd.DataFrame(overlap).to_csv(report/'neighbor_view_overlap.csv',index=False)
    candidate_checks = 0
    for condition,part in frame[frame.method.eq('A') & frame.feature_scope.eq('neighbor_pool') & frame.batching.astype(str).eq('25') & frame.judges.eq(1)].groupby('condition'):
        for view in cfg['object_embedding_views']:
            last = None
            for k in cfg['neighbor_k']:
                row = part[part.embedding_view.eq(view)&part.k.eq(k)].iloc[0]
                z = np.load(output/condition/f'candidate_pairs_{view}_k{k}.npz')
                values = verify_packed(z['packed'],tuple(z['shape']),int(row.unique_unassigned_unjudged))
                if last is not None and (last & ~values).any(): raise ValueError('Increasing k lost candidates')
                if int(row.unique_associations) != int(values.sum()): raise ValueError('Repeated requests counted as unique associations')
                last = values; candidate_checks += 1
    ledger = core.previous.ledger_snapshot(core.PROJECT/settings['budget_ledger'])
    if ledger != json.loads((output/'ledger_after.json').read_text()): raise ValueError('Ledger changed since analysis')
    core.previous.io.freeze(report/'checks.json',dict(complete=True,original_hashes_checked=checked,configurations=len(frame),
        expanded_tokens_reproduce_costs=True,candidate_masks_verified=candidate_checks,monotonic_k=True,
        ledger_readonly_unchanged=True,no_paid_calls=True,no_matrix_changes=True))
    core.previous.io.freeze(report/'manifest.json',dict(
        sources={str(Path(__file__)):core.previous.io.sha(Path(__file__)),str(source/'manifest.json'):core.previous.io.sha(source/'manifest.json'),
                 str(core.CONFIG):core.previous.io.sha(core.CONFIG)},
        files={str(p):core.previous.io.sha(p) for p in report.iterdir() if p.is_file()}))
    print('Completed V6 independent audit:',checked,'hash checks,',candidate_checks,'candidate masks,',len(frame),'token/cost rows')


if __name__ == '__main__':
    run()
