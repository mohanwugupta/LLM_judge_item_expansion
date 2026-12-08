#!/usr/bin/env python3
"""Offline completion candidates and actual-payload cost accounting; no API transport."""
from functools import lru_cache
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd

import v5_semantic_feasibility as previous
from leuven_expansion.hosted_support.clients import build_payload
from leuven_expansion.hosted_support.io import canonical
from leuven_expansion.hosted_support.token_accounting import count_payload

ROOT = previous.ROOT
PROJECT = previous.PROJECT
CONFIG = ROOT / 'configs/v6_completion_feasibility.json'
STATUSES = ['positive', 'negative', 'uncertain']


def object_neighbors(values, k):
    e = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(e, axis=1)
    if np.any(norm == 0) or not np.isfinite(e).all() or not 0 < k < len(e):
        raise ValueError('Finite nonzero embeddings and 0<k<n required')
    e = e / norm[:, None]
    score = e @ e.T
    np.fill_diagonal(score, -np.inf)
    return np.argsort(-score, axis=1, kind='stable')[:, :k]


def completion_candidates(positive, negative, neighbors):
    x = np.asarray(positive, dtype=bool)
    result = np.zeros_like(x)
    for i, nn in enumerate(neighbors):
        result[i] = np.any(x[nn], axis=0) & ~x[i] & ~negative[i]
    return result


def cluster_negatives(negative, groups):
    return np.stack([np.asarray(negative)[:, group].all(axis=1) for group in groups], axis=1)


def object_batches(objects, size):
    if size == 'category':
        return [part.index.tolist() for _, part in objects.groupby('category', sort=True)]
    return [list(range(start, min(start + size, len(objects)))) for start in range(0, len(objects), size)]


def prevalence_pilot(prevalence, size, seed):
    p = np.asarray(prevalence)
    bins = [np.flatnonzero(p == 1), np.flatnonzero(p == 2), np.flatnonzero(p == 3),
            np.flatnonzero((p >= 4) & (p <= 9)), np.flatnonzero(p >= 10)]
    rng = np.random.default_rng(seed)
    bins = [rng.permutation(b).tolist() for b in bins]
    chosen = []
    while len(chosen) < min(size, len(p)):
        progress = False
        for group in bins:
            if group and len(chosen) < size:
                chosen.append(group.pop()); progress = True
        if not progress:
            break
    return np.sort(chosen)


def response_schema(ids):
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError('Nonempty unique IDs required')
    return dict(type='object', additionalProperties=False, required=['judgments'], properties=dict(
        judgments=dict(type='array', minItems=len(ids), maxItems=len(ids), items=dict(
            type='object', additionalProperties=False, required=['id', 'status'], properties=dict(
                id=dict(type='string', enum=list(ids)), status=dict(type='string', enum=STATUSES))))))


def validate_response(response, ids):
    import jsonschema
    try:
        jsonschema.validate(response, response_schema(ids))
    except jsonschema.ValidationError as error:
        raise ValueError('Incomplete or invalid applicability response') from error
    rows = response['judgments']
    if len(rows) != len(ids) or len({r['id'] for r in rows}) != len(ids) or {r['id'] for r in rows} != set(ids):
        raise ValueError('Missing, duplicated or unexpected IDs: never infer negative')
    return {r['id']: r['status'] for r in rows}


def forecast(rows, judges, prices, disputed_fraction, retry_fraction):
    """Full-request escalation; nominal cell independence is an explicit assumption."""
    rate = prices['accounted_input_upper_rate_per_million'] / 1e6
    out = prices['output_per_million'] / 1e6
    q = 1 - (1 - disputed_fraction) ** rows.cells.to_numpy()
    base_input = float(rows.input_tokens.sum()) * judges
    base_output = float(rows.output_tokens.sum()) * judges
    adj_input = float((rows.adj_input_tokens * q).sum())
    adj_output = float((rows.output_tokens * q).sum())
    base = base_input * rate + base_output * out
    adj = adj_input * rate + adj_output * out
    retry = retry_fraction * (base + adj)
    upper_base = float(rows.input_bound.sum()) * judges * rate + float(rows.output_cap.sum()) * judges * out
    upper_adj = float(rows.adj_input_bound.sum()) * rate + float(rows.output_cap.sum()) * out
    adj_unit = rows.adj_input_tokens * rate + rows.output_tokens * out
    lower_q = np.full(len(rows), disputed_fraction)
    upper_q = np.minimum(1., disputed_fraction * rows.cells)
    return dict(unique_associations=int(rows.cells.sum()), base_requests=len(rows) * judges,
        base_input_tokens=base_input, base_output_tokens=base_output,
        expected_adjudication_requests=float(q.sum()), expected_adjudication_input_tokens=adj_input,
        expected_adjudication_output_tokens=adj_output,
        expected_retry_requests=retry_fraction * (len(rows) * judges + float(q.sum())),
        expected_total_requests=(1 + retry_fraction) * (len(rows) * judges + float(q.sum())),
        upper_total_requests=2 * (len(rows) * judges + len(rows)),
        input_token_bound=int(rows.input_bound.sum()) * judges,
        output_token_cap_total=int(rows.output_cap.sum()) * judges,
        expected_base_usd=base, expected_adjudication_usd=adj, expected_retry_usd=retry,
        expected_usd=base + adj + retry, upper_base_usd=upper_base,
        expected_usd_correlated_cell_lower=(1+retry_fraction)*(base+float((adj_unit*lower_q).sum())),
        expected_usd_correlated_cell_upper=(1+retry_fraction)*(base+float((adj_unit*upper_q).sum())),
        upper_adjudication_usd=upper_adj, upper_retry_usd=upper_base + upper_adj,
        upper_usd=2 * (upper_base + upper_adj),
        max_input_token_surrogate=float(rows.input_tokens.max()), max_input_token_bound=int(rows.input_bound.max()),
        max_output_token_cap=int(rows.output_cap.max()))


def payload(settings, method, user, ids, cap, prior=None):
    prompt = (ROOT / f'configs/v6_{"neighbor_completion" if method == "A" else "feature_first"}_prompt.txt').read_text()
    if prior is not None:
        prompt += '\n' + (ROOT / 'configs/v6_adjudication_prompt.txt').read_text()
        user = {**user, 'prior_judgments': prior}
    body = build_payload({**settings, 'max_output_tokens': cap}, system=prompt,
                         user=canonical(user), schema=response_schema(ids))
    body['service_tier'] = 'default'
    return body


class TokenPlanner:
    def __init__(self, settings, cfg, objects):
        sys.path.append('/private/tmp/iscci-v5-deps-20261207')
        from transformers import AutoTokenizer
        embedding_cfg = json.loads((ROOT / cfg['embedding_model_config']).read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(Path(embedding_cfg['surrogate_tokenizer']).expanduser(), local_files_only=True)
        self.settings, self.cfg, self.objects = settings, cfg, objects
        self.checks = []
        self.examples = {}

    def tokens(self, value):
        return len(self.tokenizer.encode(value, add_special_tokens=False))

    def contributions(self, features):
        empty = canonical(canonical(''))[1:-1]
        b0, t0 = len(empty.encode()), self.tokens(empty)
        fragments = [canonical(canonical(f))[1:-1] for f in features]
        return (np.array([len(f.encode()) - b0 for f in fragments], dtype=np.int64),
                np.array([self.tokens(f) - t0 for f in fragments], dtype=np.int64))

    @lru_cache(maxsize=20000)
    def template(self, method, object_indices, size, judges):
        obj = [self.objects[i] for i in object_indices]
        ids = [f'f{i:03d}' for i in range(size)] if method == 'A' else [o['id'] for o in obj]
        user = dict(object=obj[0], features=[[key, ''] for key in ids]) if method == 'A' else dict(feature='', objects=obj)
        response = dict(judgments=[dict(id=key, status='uncertain') for key in ids])
        serialized = canonical(response)
        cap = len(serialized.encode()) + self.cfg['upper_reasoning_tokens_per_response']
        body = payload(self.settings, method, user, ids, cap)
        prior = [response] * judges
        adj = payload(self.settings, method, user, ids, cap, prior)
        bound = count_payload(body, self.settings)['input_token_bound']
        margin = self.settings['token_counting']['framing_margin_tokens']
        return dict(ids=ids, user=user, cap=cap, input_bound=bound,
            input_tokens=self.tokens(canonical(body)) + margin,
            output_tokens=self.tokens(serialized) + self.cfg['expected_reasoning_tokens_per_response'],
            adj_input_bound=count_payload(adj, self.settings)['input_token_bound'],
            adj_input_tokens=self.tokens(canonical(adj)) + margin)

    def check(self, method, indices, features, judges, byte_extra, token_extra):
        size = len(features) if method == 'A' else len(indices)
        t = self.template(method, tuple(indices), size, judges)
        user = {**t['user']}
        if method == 'A':
            user['features'] = [[key, f] for key, f in zip(t['ids'], features)]
        else:
            user['feature'] = features[0]
        body = payload(self.settings, method, user, t['ids'], t['cap'])
        actual = count_payload(body, self.settings)
        if actual['input_token_bound'] != t['input_bound'] + byte_extra:
            raise ValueError('Factorized actual payload byte count differs')
        self.checks.append(dict(method=method, cells=size, judges=judges,
            direct_input_bound=actual['input_token_bound'],
            surrogate_error=self.tokens(canonical(body)) + self.settings['token_counting']['framing_margin_tokens'] - t['input_tokens'] - token_extra))
        key = f'{method}_{size}_judges{judges}'
        if key not in self.examples:
            self.examples[key] = dict(synthetic_response_for_token_estimation_only=True, request=body,
                expected_response_fixture=dict(judgments=[dict(id=i, status='uncertain') for i in t['ids']]))

    def rows_a(self, candidates, features, contributions, batch, judges, validate=False):
        byte, token = contributions; parts = []
        for i, row in enumerate(candidates):
            ids = np.flatnonzero(row)
            if not len(ids):
                continue
            starts = np.arange(0, len(ids), batch)
            cells = np.minimum(batch, len(ids) - starts)
            extra_b = np.add.reduceat(byte[ids], starts)
            extra_t = np.add.reduceat(token[ids], starts)
            frames = [self.template('A', (i,), int(n), judges) for n in np.unique(cells)]
            table = {len(t['ids']): t for t in frames}
            values = {key: np.array([table[int(n)][key] for n in cells])
                      for key in ['input_bound', 'input_tokens', 'output_tokens', 'adj_input_bound', 'adj_input_tokens']}
            values['output_cap'] = np.array([table[int(n)]['cap'] for n in cells])
            for key in ['input_bound', 'adj_input_bound']: values[key] += extra_b
            for key in ['input_tokens', 'adj_input_tokens']: values[key] += extra_t
            parts.append(pd.DataFrame(dict(cells=cells, **values)))
            if validate and i in {0, 17, 99, 201, 349}:
                chosen = ids[:batch]
                self.check('A', [i], [features[j] for j in chosen], judges, int(byte[chosen].sum()), int(token[chosen].sum()))
        return pd.concat(parts, ignore_index=True)

    def rows_b(self, selected, features, contributions, batches, judges, validate=False):
        byte, token = contributions; parts = []
        for bi, indices in enumerate(batches):
            t = self.template('B', tuple(indices), len(indices), judges)
            parts.append(pd.DataFrame(dict(cells=np.full(len(selected), len(indices)),
                input_bound=t['input_bound'] + byte[selected], input_tokens=t['input_tokens'] + token[selected],
                output_tokens=t['output_tokens'], output_cap=t['cap'],
                adj_input_bound=t['adj_input_bound'] + byte[selected], adj_input_tokens=t['adj_input_tokens'] + token[selected])))
            if validate and bi in {0, len(batches)-1}:
                for f in selected[:2]: self.check('B', indices, [features[f]], judges, int(byte[f]), int(token[f]))
        return pd.concat(parts, ignore_index=True)


def load_inventories(cfg, output):
    catalog, raw, _ = previous.inventory()
    raw_values = raw.to_numpy(bool)
    descriptions = dict(zip(catalog.feature_id, catalog.description))
    objects = pd.read_csv(previous.io.ASSETS / 'objects_template.csv')
    if objects.object_id.tolist() != raw.index.tolist():
        raise ValueError('Original object inventory/order mismatch')
    resolutions = pd.read_csv(PROJECT / cfg['judgments'])
    source_b = resolutions[resolutions.conditions.str.contains("'B'", regex=False)]
    if source_b.duplicated(['object_id', 'candidate_id']).any():
        raise ValueError('Duplicated judgment resolution')
    negatives = np.zeros(raw.shape, dtype=bool)
    ri = {v:i for i,v in enumerate(raw.index)}; ci = {v:i for i,v in enumerate(raw.columns)}
    valid = source_b.source_judged.eq(True) & source_b.final_feature_value.eq(0) & source_b.needs_human_audit.eq(False)
    for row in source_b[valid].itertuples():
        if row.candidate_id not in ci or row.object_id not in ri: raise ValueError('Unknown original judgment ID')
        negatives[ri[row.object_id], ci[row.candidate_id]] = True
    inventory = [('v3_1_B', raw_values, negatives,
                  raw.columns.tolist(), [dict(description=descriptions[f], aliases=[]) for f in raw.columns])]
    sources = [previous.GEN, previous.FINAL / 'source_resolutions.csv', PROJECT / cfg['judgments'],
               previous.io.ASSETS / 'objects_template.csv', PROJECT / cfg['resolved_objects']]
    for label in cfg['v5_conditions']:
        directory = ROOT / cfg['v5_directory'] / label
        x = pd.read_csv(directory / 'presence_matrix.csv', index_col=0)
        assignment = pd.read_csv(directory / 'assignments.csv')
        if x.index.tolist() != raw.index.tolist(): raise ValueError('Consolidated object inventory differs')
        members = assignment.groupby('cluster_id', sort=False)
        groups = [[ci[f] for f in members.get_group(cluster).original_feature_id] for cluster in x.columns]
        reconstructed = np.stack([raw_values[:, g].any(1) for g in groups], axis=1)
        if not np.array_equal(x.to_numpy(bool), reconstructed): raise ValueError('Consolidated provenance mismatch')
        features = []
        for cluster in x.columns:
            part = members.get_group(cluster)
            text = str(part.canonical_original_description.iloc[0])
            features.append(dict(description=text, aliases=sorted(set(part.original_description)-{text})))
        inventory.append((label, x.to_numpy(bool), cluster_negatives(negatives, groups), x.columns.tolist(), features))
        sources += [directory / 'presence_matrix.csv', directory / 'assignments.csv']
    records = json.loads((PROJECT / cfg['resolved_objects']).read_text())
    identity = {r['object_id']: r for r in records}
    prompt_objects = []
    for r in objects.itertuples():
        v = identity[r.object_id]
        if v['original_name'] != r.original_name: raise ValueError('Identity changed original name')
        prompt_objects.append(dict(id=r.object_id, name=r.original_name, category=r.category,
            automated_identity_note=v['inferred_meaning'], identity_uncertain=bool(v['uncertain'])))
    previous.io.freeze(output / 'negative_provenance.json', dict(
        source=str(PROJECT / cfg['judgments']), interpretation='Only completed source_judged score=0 and needs_human_audit=false count as explicit negative. Missing/not-generated is unknown.',
        raw_explicit_negative_cells=int(negatives.sum()), negative_and_generated_positive=int((negatives & raw_values).sum()),
        consolidated_rule='Consolidated negative requires verified negatives for EVERY source member; any positive remains assigned. Conflicts retained, never silently resolved.'))
    return inventory, objects, prompt_objects, sources


def embed_objects(objects, cfg, output):
    embedding_cfg = json.loads((ROOT / cfg['embedding_model_config']).read_text())
    sys.path.append(embedding_cfg['local_dependency_directory'])
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    snapshot = Path(embedding_cfg['local_snapshot']).expanduser()
    model = SentenceTransformer(str(snapshot), device='cpu', local_files_only=True)
    views = {}; started = time.perf_counter()
    for view in cfg['object_embedding_views']:
        texts = objects.original_name.tolist() if view == 'name_only' else [f'{r.original_name}; original category: {r.category}' for r in objects.itertuples()]
        if max(map(len, model.tokenizer(texts, truncation=False)['input_ids'])) > model.max_seq_length:
            raise ValueError('Refuse identity text truncation')
        values = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        np.save(output / f'object_embeddings_{view}.npy', values)
        previous.io.freeze(output / f'object_embedding_texts_{view}.json', texts)
        views[view] = values
    previous.io.freeze(output / 'object_embedding_config.json', dict(model=embedding_cfg['model_id'], revision=embedding_cfg['revision'],
        files={str(p.relative_to(snapshot)):previous.io.sha(p) for p in snapshot.rglob('*') if p.is_file()},
        device='cpu', dtype='float32', normalize=True, seconds=time.perf_counter()-started,
        no_network=True, no_generated_features_or_human_behavior_in_embedding=True,
        category_caveat='Original categories can be broad or inaccurate; name_only is a retrieval sensitivity, not a replacement identity.'))
    return views


def run():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    cfg = json.loads(CONFIG.read_text()); output = ROOT / cfg['output_directory']; report = ROOT / cfg['report_directory']
    if (report / 'manifest.json').exists():
        record = json.loads((report / 'manifest.json').read_text())
        for path, digest in {**record['sources'], **record['files']}.items():
            if previous.io.sha(Path(path)) != digest: raise ValueError('Completed V6 source or result changed')
        print('Verified complete offline V6 analysis:', report); return
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    settings = json.loads((PROJECT / cfg['cost_source']).read_text())
    budget = previous.ledger_snapshot(PROJECT / settings['budget_ledger'])
    previous.io.freeze(output / 'ledger_before.json', budget)
    inventory, objects, prompt_objects, sources = load_inventories(cfg, output)
    sources += [CONFIG, Path(__file__), Path(previous.__file__), ROOT / cfg['embedding_model_config'], PROJECT / cfg['cost_source']]
    sources += sorted((ROOT / 'configs').glob('v6_*prompt.txt'))
    hashes = {str(p): previous.io.sha(p) for p in sources}
    previous.io.freeze(output / 'source_hashes.json', hashes)
    views = embed_objects(objects, cfg, output)
    neighbors = {}
    for view, e in views.items():
        neighbors[view] = object_neighbors(e, max(cfg['neighbor_k']))
        np.save(output / f'object_neighbors_{view}.npy', neighbors[view])
    planner = TokenPlanner(settings, cfg, prompt_objects)
    rows = []; inventories = []; pilots = []
    for label, positive, negative, feature_ids, features in inventory:
        print(json.dumps(dict(stage='inventory', condition=label, features=len(feature_ids))), flush=True)
        folder = output / label; folder.mkdir(exist_ok=True)
        prevalence = positive.sum(0); eligible = ~(positive | negative); denominator = int(eligible.sum())
        inventory_table = pd.DataFrame(dict(feature_id=feature_ids, description=[f['description'] for f in features],
            aliases=[canonical(f['aliases']) for f in features], prevalence=prevalence,
            verified_negative_objects=negative.sum(0), unassigned_unjudged_objects=eligible.sum(0)))
        inventory_table.to_csv(folder / 'feature_inventory.csv', index=False)
        inventories.append(dict(condition=label, objects=len(objects), features=len(features),
            assigned_positive_cells=int(positive.sum()), verified_negative_cells=int(negative.sum()),
            conflicting_positive_negative=int((positive & negative).sum()), unassigned_unjudged_cells=denominator))
        extra = planner.contributions(features)
        pilot = prevalence_pilot(prevalence, cfg['pilot_features'], cfg['seed'])
        pilots.extend(dict(condition=label, feature_id=feature_ids[i], prevalence=int(prevalence[i])) for i in pilot)
        for view, nn in neighbors.items():
            for k in cfg['neighbor_k']:
                candidates = completion_candidates(positive, negative, nn[:, :k])
                count = int(candidates.sum())
                np.savez_compressed(folder / f'candidate_pairs_{view}_k{k}.npz', packed=np.packbits(candidates, axis=1), shape=candidates.shape)
                for batch in cfg['feature_batch_sizes']:
                    for judges in cfg['judges']:
                        for scope in ['neighbor_pool', 'pilot100']:
                            mask = candidates
                            if scope == 'pilot100':
                                mask = np.zeros_like(candidates); mask[:, pilot] = candidates[:, pilot]
                            r = planner.rows_a(mask, features, extra, batch, judges,
                                validate=label in cfg['primary_conditions'] and k == 5 and scope == 'neighbor_pool')
                            values = forecast(r, judges, settings['prices'], cfg['uncertain_or_disputed_cell_fraction'], cfg['retry_fraction'])
                            covered = int(mask.sum())
                            rows.append(dict(condition=label, method='A', embedding_view=view, k=k, batching=batch, feature_scope=scope, judges=judges,
                                unique_unassigned_unjudged=covered, unassigned_unjudged_denominator=denominator, coverage=covered/denominator,
                                estimated_requests_over_legacy_input_limit=int(r.input_tokens.gt(settings['max_input_tokens']).sum())*judges,
                                byte_bound_requests_over_legacy_input_limit=int(r.input_bound.gt(settings['max_input_tokens']).sum())*judges, **values))
        scopes = dict(all=np.arange(len(features)), ge2=np.flatnonzero(prevalence >= 2), ge4=np.flatnonzero(prevalence >= 4), pilot100=pilot)
        for scope, selected in scopes.items():
            known = int(eligible[:, selected].sum())
            for batch in cfg['object_batch_sizes']:
                batches = object_batches(objects, batch)
                for judges in cfg['judges']:
                    r = planner.rows_b(selected, features, extra, batches, judges,
                                       validate=label in cfg['primary_conditions'] and scope == 'pilot100')
                    values = forecast(r, judges, settings['prices'], cfg['uncertain_or_disputed_cell_fraction'], cfg['retry_fraction'])
                    rows.append(dict(condition=label, method='B', embedding_view='not_used', k=0, batching=batch, feature_scope=scope, judges=judges,
                        selected_features=len(selected), unique_unassigned_unjudged=known,
                        unassigned_unjudged_denominator=denominator, coverage=known/denominator,
                        estimated_requests_over_legacy_input_limit=int(r.input_tokens.gt(settings['max_input_tokens']).sum())*judges,
                        byte_bound_requests_over_legacy_input_limit=int(r.input_bound.gt(settings['max_input_tokens']).sum())*judges, **values))
    metrics = pd.DataFrame(rows); metrics['fits_current_remaining_expected'] = metrics.expected_usd.le(budget['remaining_usd'])
    metrics['fits_current_remaining_upper'] = metrics.upper_usd.le(budget['remaining_usd'])
    metrics['expected_usd_per_1000_new_cells'] = metrics.expected_usd / metrics.unique_unassigned_unjudged * 1000
    metrics['wall_seconds_rate_limit_lower'] = metrics.expected_total_requests / settings['max_requests_per_second']
    metrics['wall_seconds_assuming_10s_latency_16workers'] = metrics.expected_total_requests / min(settings['max_requests_per_second'],16/10)
    metrics.to_csv(report / 'cost_coverage.csv', index=False)
    pd.DataFrame(inventories).to_csv(report / 'inventory_summary.csv', index=False)
    pd.DataFrame(pilots).to_csv(report / 'stratified_pilot_features.csv', index=False)
    objects.to_csv(output / 'original_objects.csv', index=False)
    previous.io.freeze(output / 'prompt_objects.json', prompt_objects)
    pd.DataFrame(planner.checks).to_csv(report / 'token_count_validation.csv', index=False)
    previous.io.freeze(output / 'payload_examples.json', planner.examples)
    previous.io.freeze(output / 'response_schemas.json', {str(n):response_schema([f'ISC{i:04d}' for i in range(n)]) for n in [1,10,25,50,100,350]})
    previous.io.freeze(output / 'token_cost_assumptions.json', dict(pricing=cfg['price_verification'],
        input_rate_used=settings['prices']['accounted_input_upper_rate_per_million'], output_rate_used=settings['prices']['output_per_million'],
        surrogate='Cached GPT2 BPE on actual serialized Responses payload; additive feature contributions checked against full payloads; NOT Luna token counts.',
        input_bound='Existing count_payload UTF8 actual serialized payload bytes plus256 framing tokens.',
        output='Synthetic all-uncertain JSON length plus256 assumed reasoning tokens expected; JSON bytes plus1024 reasoning tokens output cap. No actual judgments or reasoning usage observed.',
        uncertainty='Assume .20 probability per cell of unresolved/uncertain/disputed outcome; full batch adjudication probability 1-(1-.20)^n assumes independent cell outcomes. Correlation unknown; not an empirical estimate.',
        upper='Every original request consumes full byte-bound input and capped output, every batch adjudicated with maximum prior responses, and both phases retried once, including possibly charged failures.',
        retries='Nominal .02 per request, bounded one additional attempt per primary judgment or adjudication; no unbounded fallback.',
        judges='Three fresh requests, no shared prior evidence in first pass. Identical model draws may be correlated; statistical independence not guaranteed.',
        no_paid_execution_or_budget_authorization=True))
    after = previous.ledger_snapshot(PROJECT / settings['budget_ledger'])
    if budget != after: raise ValueError('Shared budget changed during offline analysis; investigate before publishing')
    previous.io.freeze(output / 'ledger_after.json', after)
    previous.io.freeze(output / 'runtime.json', dict(seconds=time.perf_counter()-started,
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        object_cosine_cells=350*350, no_provider_requests=True,
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','transformers','sentence-transformers']}))
    render(metrics, inventories, budget, cfg, output, report)
    for path, digest in hashes.items():
        if previous.io.sha(Path(path)) != digest: raise ValueError('Protected source changed')
    previous.io.freeze(report / 'manifest.json', dict(complete=True, no_paid_calls=True, no_training=True, no_matrix_changes=True,
        sources=hashes, files={str(p):previous.io.sha(p) for base in [output,report] for p in base.rglob('*') if p.is_file()}))
    print('Completed offline V6 analysis:', report)


def render(metrics, inventories, budget, cfg, output, report):
    sys.path.append(str(ROOT / 'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    for ax, condition in zip(axes, cfg['primary_conditions']):
        selected = metrics[metrics.condition.eq(condition) & metrics.judges.eq(1)]
        a = selected[selected.method.eq('A') & selected.embedding_view.eq('name_category')]
        for batch, part in a.groupby('batching'):
            part = part.sort_values('coverage'); ax.plot(part.coverage*100, part.expected_usd, marker='o', label=f'A: {batch} features/request')
        b = selected[selected.method.eq('B') & selected.batching.astype(str).eq('50')]
        ax.scatter(b.coverage*100, b.expected_usd, marker='s', color='#a34c3c', label='B: 50 objects/request')
        for r in b.itertuples(): ax.annotate(r.feature_scope, (r.coverage*100,r.expected_usd),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Unassigned, unjudged associations covered (%)', ylabel='Expected USD (surrogate)', title=condition, yscale='log')
        ax.legend(fontsize=8)
    for ext in ['png','pdf']: fig.savefig(report / f'cost_coverage.{ext}', dpi=180)
    plt.close(fig)
    primary = metrics[metrics.condition.isin(cfg['primary_conditions']) & metrics.judges.eq(1) &
        ((metrics.method.eq('A') & metrics.embedding_view.eq('name_category') & metrics.batching.astype(str).eq('25')) |
         (metrics.method.eq('B') & metrics.feature_scope.isin(['all','ge2','ge4','pilot100'])))]
    primary.to_csv(report / 'side_by_side.csv', index=False)
    lines = ['# V6 Semantic Feature Completion: Offline Cost and Feasibility','',
        'No paid API calls, matrix edits, budget changes, or ISC/ISC-CI training. Costs are forecasts, not measured provider usage.',
        '', '## Inventory and Coverage','',
        'All350 original object IDs/names retained. V5 aliases and original member provenance are preserved. Missing generation is unknown, not negative. Only explicit completed score=0/no-audit source judgments count as negatives; consolidated negatives require every member negative. Existing generated positives and conflicting negative evidence are retained separately, not silently resolved.',
        '', '## Selected Comparisons (One Initial Judge)','',
        '| Inventory | Method | Scope / k | Batch | New cells | Coverage | Initial requests | Expected USD | Upper USD |',
        '|---|---|---|---|---:|---:|---:|---:|---:|']
    for r in primary.itertuples():
        lines.append(f'| {r.condition} | {r.method} | {r.k if r.method=="A" else r.feature_scope} | {r.batching} | {r.unique_unassigned_unjudged:,} | {r.coverage:.1%} | {r.base_requests:,} | ${r.expected_usd:.2f} | ${r.upper_usd:.2f} |')
    lines += ['', 'Every requested batching,scope,inventory,k,embedding view and one/three-judge configuration is in cost_coverage.csv. A rows exclude known cells; B rows include full requested objects (including known cells), and coverage counts only distinct eligible missing cells. Repeated judges never multiply unique coverage.',
        '', '## Accounting and Limits','',
        f'Read-only shared ledger: cap ${budget["cap_usd"]:.8f}, settled ${budget["settled_usd"]:.8f}, uncertain reserved ${budget["reserved_usd"]:.8f}, remaining ${budget["remaining_usd"]:.8f}. No new spending authorization.',
        'Official Luna pricing checked 2026-12-08: standard input .10/M,cache write .125/M,cached input .01/M,output .50/M. Use existing conservative .125/M input and .50/M output; no cache or Batch discounts. Source: https://developers.openai.com/api/docs/models/gpt-6-luna . Reverify before any future production.',
        'Input and output token estimates use cached GPT2 on the proposed actual payload/schema, NOT the Luna tokenizer. Provider token counting was not called. Exact byte bounds reuse existing count_payload. Synthetic all-uncertain outputs are token fixtures, not model judgments. Expected reasoning256/request and upper1024/request are assumptions. Output caps scale with batch size; the old700-token judgment cap is NOT sufficient for the larger structured lists.',
        'Expected total includes .20 disputed/uncertain probability per cell, full-request escalation with probability1-(.8)^n, plus2% retries for primary and adjudication. Cell independence is an unverified scenario: correlated-cell lower/upper event bounds differ. Worst case escalates every batch and retries each phase once, preserving uncertain charges. Upper cost is conditional on enforcing these finite output/retry caps, not an unconditional service guarantee.',
        'Full350 and category batches can exceed the old16000-token controller ceiling: see estimated and byte-bound over-limit columns. Byte bounds are conservative, not exact provider counts. Model context capacity does not override local controller limits. Structured-output enum/schema compatibility, exact provider counts, finish reasons and complete ID coverage must pass a separately authorized smoke test.',
        '', '## Pilot and Scale Recommendations','',
        'V6-A: begin with k5 and25 features/request using original name+category embeddings; compare a fixed name-only retrieval sensitivity. Use a deterministic100-feature prevalence-stratified subset of the candidate pool before scaling. Candidate counts are opportunities, not expected positives, and category errors can misdirect retrieval.',
        'V6-B: use the saved100-feature prevalence-stratified pilot,50 objects/request,three fresh initial judgments only if separately budget-authorized. First validate all350 labels against an alternate object order and smaller batches on overlapping pilot cells; list-wise interference, category batching and correlated repeated judgments are unresolved risks. Do not assume lower cost means equivalence to atomic judging.',
        'Conditional scaling: V6-A k10-20 with25 features/request is the targeted option; V6-B50-object batches and prevalence>=2 is the broader shared-feature option. Full-inventory B buys maximal eligible coverage but may be expensive. These are engineering starting points, not empirically optimal thresholds. Choose only after paid-pilot validity/uncertainty/positive-yield measures are separately authorized and obtained.',
        '', '## Reproduction and Provenance','',
        'Run .venv/bin/python ISC-CI_LLM_validation/v6_completion_feasibility.py with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1. Cached MiniLM revision and object embedding texts/hashes are saved; name/category retrieval never uses human judgments or human-trained embeddings. Neighbor arrays are directed, exclude self, use stable ties; candidate NPZs are deduplicated packed masks indexed by saved inventory IDs and original objects. No features are merged or scientific matrices changed.',
        'Prompt files are configs/v6_neighbor_completion_prompt.txt, v6_feature_first_prompt.txt and v6_adjudication_prompt.txt. Full example Responses payloads, synthetic outputs and response schemas are saved. Missing/duplicate IDs are errors; omission is never negative. All source/output hashes, original/automated identity metadata, pilot feature IDs, read-only ledger snapshots, local timings and peak RSS are preserved.']
    (report / 'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    run()
