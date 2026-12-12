"""E1/E2/E3: immutable statistical repairs and frozen-context query controls.

All writes belong to the new study's E namespace. Native training is never
scheduled here; readout fits require the parent's verified preflight explicitly.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy

from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study

SEEDS = (0, 1, 2, 3)
COMPONENTS = ('Q1_explicit', 'I_adaptive', 'P_cardinality', 'P_product')
METRICS = ('excess_brier', 'excess_logloss')
APPLICATION_PAIRS = (('Q1_explicit', 'Q0_native'), ('Q2_known', 'Q1_explicit'),
                     ('Q2_oof', 'Q1_explicit'), ('Q3_explicit', 'Q1_explicit'),
                     ('Q4_known', 'Q2_known'), ('Q4_oof', 'Q2_oof'))
ROUNDING_TOLERANCE = 1e-12
READOUT_PASSES = 80


def bootstrap_summary(observed, samples):
    """Centered two-sided tail on finite draws, never on undefined estimates."""
    samples = np.asarray(samples, dtype=np.float64).ravel()
    finite = samples[np.isfinite(samples)]
    result = dict(ci_low=np.nan, ci_high=np.nan, p_centered_bootstrap=np.nan,
                  requested_bootstrap_draws=len(samples), valid_bootstrap_draws=len(finite),
                  invalid_bootstrap_draws=len(samples)-len(finite), p_denominator=0)
    if not np.isfinite(observed):
        return dict(result, status='undefined_observed')
    if not len(finite):
        return dict(result, status='undefined_bootstrap')
    result.update(ci_low=float(np.quantile(finite, .025)), ci_high=float(np.quantile(finite, .975)),
                  p_centered_bootstrap=float((1+np.count_nonzero(abs(finite-observed) >= abs(observed)))/(1+len(finite))),
                  p_denominator=1+len(finite))
    return dict(result, status='defined' if len(finite) == len(samples) else 'partial_bootstrap')


def holm_finite(p):
    values = np.asarray(p, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(values))
    if np.any((values[valid] < 0) | (values[valid] > 1)):
        raise ValueError('Invalid probability in Holm family')
    result = np.full(values.shape, np.nan)
    order = valid[np.argsort(values[valid], kind='stable')]
    result[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(order)-np.arange(len(order)))))
    return result


def correct_families(frame, family_columns):
    """Retain every prespecified row, recording both full and finite family sizes."""
    result = frame.copy()
    result['holm_p'] = np.nan
    result['family_tests'] = 0
    result['family_defined_tests'] = 0
    for _, part in result.groupby(family_columns, sort=False, dropna=False):
        result.loc[part.index, 'holm_p'] = holm_finite(part.p_centered_bootstrap.to_numpy())
        result.loc[part.index, 'family_tests'] = len(part)
        result.loc[part.index, 'family_defined_tests'] = int(np.isfinite(part.p_centered_bootstrap).sum())
    return result


def _bounded(values):
    values = np.asarray(values, dtype=np.float64)
    gross = np.isfinite(values) & ((values < -ROUNDING_TOLERANCE) | (values > 1+ROUNDING_TOLERANCE))
    roundoff = np.isfinite(values) & ~gross & ((values < 0) | (values > 1))
    clipped = np.clip(values, 0., 1.)
    return clipped, gross, roundoff


def query_diagnostics(p, truth, support):
    """Strict episode-level proper losses; invalid non-support queries stay missing.

    Exact posterior membership products can exceed one by a few float64 ulps.
    Only that rounding band is repaired. No nanmean hides invalid queries, and
    the original support-query exclusions apply before validity assessment.
    """
    p = np.asarray(p, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    support = np.asarray(support)
    if p.ndim != 2 or p.shape != truth.shape or len(support) != len(p):
        raise ValueError('Query diagnostic shape mismatch')
    t, invalid_t, rounding_t = _bounded(truth)
    q, invalid_p, rounding_p = _bounded(p)
    audit = dict(target_roundoff_clipped=int(rounding_t.sum()), target_gross_invalid=int(invalid_t.sum()),
                 target_nonfinite=int((~np.isfinite(truth)).sum()), prediction_roundoff_clipped=int(rounding_p.sum()),
                 prediction_gross_invalid=int(invalid_p.sum()), prediction_nonfinite=int((~np.isfinite(p)).sum()),
                 prediction_exact_zero=int((p == 0).sum()), prediction_exact_one=int((p == 1).sum()),
                 unsupported_episodes=0)
    rows = []
    for i in range(len(q)):
        mask = np.ones(q.shape[1], dtype=bool)
        ids = support[i][(support[i] >= 0) & (support[i] < q.shape[1])].astype(int)
        mask[ids] = False
        status = 'defined'
        if not np.isfinite(truth[i]).any():
            status = 'unsupported_context'
            audit['unsupported_episodes'] += 1
        elif not mask.any():
            status = 'no_eligible_queries'
        elif invalid_t[i, mask].any() or not np.isfinite(truth[i, mask]).all():
            status = 'invalid_target'
        elif invalid_p[i, mask].any():
            status = 'invalid_prediction'
        elif not np.isfinite(q[i, mask]).all():
            status = 'nonfinite_prediction'
        row = dict(episode=i, support_count=len(np.unique(ids)), eligible_queries=int(mask.sum()),
                   valid_queries=0, status=status, excess_brier=np.nan, excess_logloss=np.nan)
        if status == 'defined':
            a = np.clip(q[i, mask], 1e-7, 1-1e-7)
            b = t[i, mask]
            oracle = -xlogy(b, b)-xlogy(1-b, 1-b)
            row.update(valid_queries=int(mask.sum()), excess_brier=float(np.mean((a-b)**2)),
                       excess_logloss=float(np.mean(-xlogy(b, a)-xlogy(1-b, 1-a)-oracle)))
        rows.append(row)
    return pd.DataFrame(rows), audit


def stable_diagnostic(p, truth, support, posterior=None, exact=None, generating=None, prevalence=None):
    """Drop-in original diagnostic contract, with stable float64 proper losses."""
    from scipy.stats import spearmanr
    p = np.asarray(p, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    frame, audit = query_diagnostics(p, truth, support)
    frame['ranking_spearman'] = np.nan
    calibration = []
    for i, row in frame.iterrows():
        if row.status == 'defined':
            mask = np.ones(p.shape[1], dtype=bool)
            ids = np.asarray(support[i], int)
            mask[ids[(ids >= 0) & (ids < len(mask))]] = False
            a = np.clip(p[i, mask], 1e-7, 1-1e-7)
            t = np.clip(truth[i, mask], 0, 1)
            if len(np.unique(a)) > 1 and len(np.unique(t)) > 1:
                frame.loc[i, 'ranking_spearman'] = float(spearmanr(a, t).statistic)
            for b in range(10):
                use = (a >= b/10) & (a < (b+1)/10)
                if use.any():
                    calibration.append(dict(episode=i, bin=b, n=int(use.sum()), prediction=float(a[use].mean()), target=float(t[use].mean())))
        if posterior is not None and exact is not None:
            e = np.asarray(exact[i], np.float64)
            learned = np.asarray(posterior[i], np.float64)
            defined = np.isfinite(e).all() and np.isfinite(learned).all() and (e >= 0).all() and (learned >= 0).all()
            frame.loc[i, 'context_kl'] = float(np.sum(xlogy(e, np.maximum(e, 1e-30)/np.maximum(learned, 1e-30)))) if defined else np.nan
            frame.loc[i, 'entropy'] = float(-xlogy(e, e).sum()) if defined else np.nan
            frame.loc[i, 'compatible'] = int((e > 0).sum()) if defined else np.nan
        if generating is not None:
            frame.loc[i, 'generating_feature'] = int(generating[i])
            frame.loc[i, 'generating_prevalence'] = int(prevalence[generating[i]])
    frame.attrs['numerical_audit'] = audit
    return frame, pd.DataFrame(calibration, columns=['episode', 'bin', 'n', 'prediction', 'target'])


def paired_episodes(frame, a, b, metric, label='mechanism'):
    sides = [frame.loc[frame[label].eq(name), ['episode', metric]] for name in [a, b]]
    if any(side.episode.duplicated().any() for side in sides):
        raise ValueError('Duplicate episode identities')
    if not len(sides[0]) or set(sides[0].episode) != set(sides[1].episode):
        raise ValueError('Unpaired episode inventory')
    return sides[0].set_index('episode').sort_index()[metric].to_numpy(float)-sides[1].set_index('episode').sort_index()[metric].to_numpy(float)


def computational_bootstrap(values, draws=2000, seed=20261219):
    """Paired draw/seed/episode bootstrap; do not condition away observed NaNs."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 3 or not all(v.shape) or draws < 1:
        raise ValueError('Expected nonempty draw x seed x episode array')
    d, s, n = v.shape
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for i in range(draws):
        ss = rng.integers(s, size=s)
        samples[i] = np.mean([v[dd, ss][:, rng.integers(n, size=n)].mean() for dd in rng.integers(d, size=d)])
    observed = float(v.mean())
    return dict(difference=observed, matrix_draws=d, model_seeds=s, episodes=n,
                undefined_observations=int((~np.isfinite(v)).sum()), **bootstrap_summary(observed, samples))


def outcome_inventory(tasks=None):
    """Outcome-blind expected items from original common228 task definitions."""
    from iscci_validation.behavior import item_table
    if tasks is None:
        from .unified_evaluation import _tasks
        tasks = _tasks('common')
    if not tasks:
        raise ValueError('Original task inventory unavailable')
    frames = [item_table(task, data)[0] for task, data in tasks.items() if task != 'phenomena']
    result = pd.concat(frames, ignore_index=True)
    columns = ['task', 'dataset', 'item_id', 'cluster_id', 'human', 'paper_selected']
    if result.duplicated(['task', 'dataset', 'item_id']).any():
        raise ValueError('Duplicate original outcome inventory')
    return result[columns]


def classify_behavior(low, high):
    if not np.isfinite([low, high]).all():
        return 'undefined_comparison'
    if high < -.05:
        return 'reliable_deterioration'
    return 'noninferior' if low > -.05 else 'inconclusive_precision'


def behavioral_audit(frame, inventory, a, b, draws=2000):
    from .foundations_completion_math import paired_difference
    rows = []
    for (task, dataset), expected in inventory.groupby(['task', 'dataset'], observed=True):
        data = frame[frame.family.isin([a, b]) & frame.task.eq(task) & frame.dataset.eq(dataset) & frame.item_id.isin(expected.item_id)].copy()
        ids = set(expected.loc[np.isfinite(expected.human), 'item_id'])
        status = 'defined'
        if data.empty:
            status = 'missing_outcome'
            ids = set()
        elif data.duplicated(['family', 'draw', 'seed', 'item_id']).any():
            raise ValueError('Duplicate behavioral observational units')
        for family in [a, b]:
            for seed in SEEDS:
                part = data[data.family.eq(family) & data.seed.eq(seed)]
                if part.empty:
                    if status == 'defined':
                        status = 'missing_paired_seed'
                    ids = set()
                ids &= set(part.loc[np.isfinite(part.prediction) & np.isfinite(part.human), 'item_id'])
        if len(data):
            check = data.merge(expected[['item_id', 'human', 'cluster_id', 'paper_selected']], on='item_id', suffixes=('', '_original'), validate='many_to_one')
            for column in ['human', 'cluster_id', 'paper_selected']:
                left, right = check[column], check[column+'_original']
                equal = np.allclose(left, right, equal_nan=True) if column == 'human' else left.equals(right.rename(column))
                if not equal:
                    raise ValueError('Original behavioral metadata changed: '+column)
        coverage = len(ids)/len(expected) if len(expected) else 0.
        for metric in ['pearson_r', 'paper_statistic']:
            result = dict(difference=np.nan, ci_low=np.nan, ci_high=np.nan, p_centered_bootstrap=np.nan,
                          valid_bootstrap_draws=0, invalid_bootstrap_draws=draws, requested_bootstrap_draws=draws, p_denominator=0)
            reason = status
            if status == 'defined' and len(ids) >= 3:
                estimate, samples = paired_difference(data[data.item_id.isin(ids)], a, b, metric=metric, draws=draws, return_draws=True)
                result.update(estimate)
                result.update(bootstrap_summary(estimate['difference'], samples))
                reason = result['status']
            elif status == 'defined':
                reason = 'insufficient_shared_items'
            classification = classify_behavior(result['ci_low'], result['ci_high'])
            rows.append(dict(result, task=task, dataset=dataset, metric=metric, status=reason,
                             original_items=len(expected), shared_items=len(ids), shared_coverage=coverage,
                             coverage_pass=bool(status == 'defined' and coverage >= .9), classification=classification))
    return pd.DataFrame(rows)


def adoption_decision(computational, outcomes):
    improvement = bool(np.isfinite([computational.get('difference', np.nan), computational.get('ci_high', np.nan)]).all()
                       and computational['difference'] <= -.001 and computational['ci_high'] < 0)
    noninferiority = bool(len(outcomes) and outcomes.classification.eq('noninferior').all())
    coverage = bool(len(outcomes) and outcomes.coverage_pass.all())
    failed = outcomes.loc[~outcomes.coverage_pass | outcomes.classification.ne('noninferior')]
    return dict(computational_improvement=improvement, behavioral_noninferiority=noninferiority,
                coverage_pass=coverage, eligible=bool(improvement and noninferiority and coverage),
                failed_datasets=sorted(set(failed.task+'/'+failed.dataset)),
                computational_gate_failure=not improvement, behavioral_gate_failure=not noninferiority,
                coverage_gate_failure=not coverage)


class LearnedQueryReadout(torch.nn.Module):
    """Low-rank bilinear plus independently learned diagonal interaction.

    Inputs are the two vectors, not their analytic dot product. The diagonal
    term gives a compact full-context weighted-interaction control; all weights
    start randomly near zero rather than at the mathematical membership rule.
    """
    def __init__(self, contexts, rank=8):
        super().__init__()
        self.left = torch.nn.Linear(contexts, rank, bias=False)
        self.right = torch.nn.Linear(contexts, rank, bias=False)
        self.diagonal = torch.nn.Parameter(torch.randn(contexts)*.02)
        self.context_bias = torch.nn.Parameter(torch.randn(contexts)*.02)
        self.membership_bias = torch.nn.Parameter(torch.randn(contexts)*.02)
        self.bias = torch.nn.Parameter(torch.zeros(()))

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, context_probability, membership):
        interaction = self.left(context_probability) @ self.right(membership).T
        weighted = (context_probability*self.diagonal) @ membership.T
        return (interaction + weighted + (context_probability@self.context_bias)[:, None]
                + (membership@self.membership_bias)[None, :] + self.bias)


class LearnedQueryAdapter:
    def __init__(self, network, membership, readout):
        self.network = network.eval()
        for p in self.network.parameters():
            p.requires_grad_(False)
        self.membership = torch.as_tensor(np.asarray(membership), dtype=torch.float32)
        self.readout = readout.eval()

    def eval(self):
        self.network.eval()
        self.readout.eval()
        return self

    def get_context_rep(self, support):
        with torch.no_grad():
            return self.network.get_context_rep(support)

    def get_ft_output(self, queries, context):
        with torch.no_grad():
            cp = torch.softmax(self.network.context_to_task_output(context), -1)
            logits = self.readout(cp, self.membership)
            padding = torch.full((len(logits), 1), float(torch.logit(torch.tensor(1e-7))))
            return torch.gather(torch.cat([logits, padding], 1), 1, queries.long()).unsqueeze(-1)


def validation_convergence(losses):
    losses = np.asarray(losses, dtype=np.float64)
    window = max(2, len(losses)//5)
    finite = len(losses) >= 4 and np.isfinite(losses).all()
    change = float(abs(np.mean(losses[-window:])-np.mean(losses[-2*window:-window]))) if finite else np.nan
    converged = bool(finite and change <= .001)
    return dict(converged=converged, validation_tail_change=change, tolerance=.001,
                interpretation='validated_plateau_not_global_optimum' if converged else 'optimization_inconclusive_no_analytical_superiority_claim')


def _array_hash(values):
    a = np.ascontiguousarray(values)
    return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()


def fit_readout(context, membership, labels, validation_context, validation_labels, directory,
                seed=0, passes=READOUT_PASSES, stop_after=None, budget=None):
    """Fixed-budget Adam, exact epoch resumption, separate validation-only audit."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(a, np.float32) for a in [context, membership, labels, validation_context, validation_labels]]
    identity = dict(input_hashes=[_array_hash(a) for a in arrays], seed=int(seed), passes=passes,
                    rank=8, batch=128, learning_rate=.01, weight_decay=1e-4)
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = LearnedQueryReadout(arrays[0].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)
    cp, x, y, vp, vy = [torch.from_numpy(a) for a in arrays]
    if not all(torch.isfinite(a).all() for a in [cp, x, vp]):
        raise ValueError('Nonfinite readout input')
    rng = np.random.default_rng(seed)
    checkpoint = directory/'optimizer.pt'
    curve = []
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Readout resume identity changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']
        curve, start = saved['curve'], saved['completed_passes']
    for epoch in range(start, min(passes, stop_after if stop_after is not None else passes)):
        if budget:
            budget()
        model.train()
        order = rng.permutation(len(cp))
        for offset in range(0, len(order), 128):
            idx = order[offset:offset+128]
            target = y[idx]
            mask = torch.isfinite(target)
            if not mask.any():
                raise ValueError('No defined training supervision')
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(cp[idx], x)[mask], target[mask])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            mask = torch.isfinite(vy)
            validation = float(torch.nn.functional.binary_cross_entropy_with_logits(model(vp, x)[mask], vy[mask]))
        curve.append(dict(pass_number=epoch+1, validation_bce=validation))
        temp = directory/'optimizer.tmp'
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=rng.bit_generator.state, completed_passes=epoch+1, curve=curve), temp)
        temp.replace(checkpoint)
    info = dict(identity=identity, completed_passes=len(curve), parameters=model.parameter_count,
                unique_training_episodes=len(cp), unique_validation_episodes=len(vp),
                episode_presentations=len(cp)*len(curve), gradient_updates=len(curve)*int(np.ceil(len(cp)/128)),
                training_defined_query_labels=int(torch.isfinite(y).sum()),
                validation_defined_query_labels=int(torch.isfinite(vy).sum()),
                training_query_label_presentations=int(torch.isfinite(y).sum())*len(curve),
                **validation_convergence([r['validation_bce'] for r in curve]))
    pd.DataFrame(curve).to_csv(directory/'validation_curve.csv', index=False)
    io.atomic_json(directory/'fit_information.json', info)
    return model, info


def jobs():
    """No ISC/CI fits; small readout fits have a distinct manifest."""
    return []


def readout_jobs():
    rows = []
    for reference in study.references():
        if reference['environment'] not in ['human_unified', 'v6'] or reference['representation'] != 'ISC64':
            continue
        for membership in ['explicit', 'known', 'oof']:
            ident = 'E3_'+reference['id']+'_'+membership
            rows.append(dict(reference, id=ident, reference_id=reference['id'], kind='readout', membership=membership,
                             directory=str(study.OUTPUT/'E/readouts'/ident), train_episodes=2048,
                             validation_episodes=512, test_episodes=512, optimization_passes=READOUT_PASSES,
                             new_isc_fits=0, new_ci_fits=0, estimated_cpu_hours=[.05, .25]))
    return rows


def _historical():
    # Constants only: never call historical prepare()/plan(), which can write.
    from . import hybrid_improvements_study
    return hybrid_improvements_study.OUTPUT, hybrid_improvements_study.REPORT


def _verify_sources(sources):
    for filename, digest in sources.items():
        if io.sha(Path(filename)) != digest:
            raise ValueError('Frozen input changed: '+filename)


def prepare():
    folder = study.OUTPUT/'E/preparation'
    if study.done(folder):
        record = study.read(folder/'manifest.json')
        _verify_sources(record['sources'])
        return record
    cfg = study.config()
    if (cfg['readout_train_episodes'], cfg['readout_test_episodes'], cfg['bootstrap_draws']) != (2048, 512, 2000):
        raise ValueError('Frozen E protocol changed')
    report = study.REPORT/'E'
    report.mkdir(parents=True, exist_ok=True)
    old_output, old_report = _historical()
    prior_manifest = study.read(old_report/'reproducibility_manifest.json')
    for key in ['source_hashes', 'report_hashes', 'parent_snapshot_hashes']:
        _verify_sources(prior_manifest.get(key, {}))
    sources = {str(p): io.sha(p) for p in [old_output/'registry.json', old_output/'fit_manifest.json',
               old_report/'paired_computational_contrasts.csv', old_report/'adoption_gates.csv',
               old_report/'reproducibility_manifest.json', study.DOC/'CONTROLS_SPECIFICATION.md']}
    record = dict(sources=sources, native_jobs=jobs(), readout_jobs=readout_jobs(),
                  new_isc_fits=0, new_ci_fits=0, estimated_readout_cpu_hours=[1.2, 6.],
                  maximum_process_rss_bytes=6000000000, study_disk_bytes=25000000000,
                  study_cpu_hours=48, original_nova_replication='not scheduled without a specific scientific need',
                  readout_training_requires_parent_preflight=True)
    io.freeze(folder/'manifest.json', record)
    inventory = outcome_inventory()
    inventory.to_csv(folder/'original_outcome_inventory.csv', index=False)
    study.finish(folder)
    return record


def _native_matrix_map(references):
    old_output, _ = _historical()
    mapping = {j['id']: j['matrix'] for j in references}
    mapping.update({j['id']: j['context'] for j in study.read(old_output/'fit_manifest.json')['jobs'] if 'context' in j})
    causal_path = study.ROOT/'artifacts/causal_environments_20261210_v1/run_manifest.json'
    record = study.read(causal_path)
    environments = {e['id']: e['context']['path'] for e in record['environments']}
    mapping.update({j['id']: environments[j['context_environment']] for j in record['jobs'] if 'context_environment' in j})
    return mapping


def historical_diagnostic_batches():
    """Stream saved predictions; reconstruct no network and change no old file."""
    from .hybrid_improvements_readouts import exact_probabilities
    old_output, _ = _historical()
    references = study.references()
    mapping = _native_matrix_map(references)
    for j in references:
        folder = old_output/'application'/j['id']
        inputs = [folder/'query_predictions.npz', folder/'test_episodes.npz', folder/'query_diagnostics.csv']
        with np.load(inputs[0]) as z, np.load(inputs[1]) as test:
            yield dict(root='application', ident=j['id'], experiment='3.1', family=j['environment']+'_'+j['representation'],
                       draw=-1, seed=j['seed'], pairs=APPLICATION_PAIRS, label='mechanism',
                       support=test['support'], truth=test['truth'], predictions={k: z[k] for k in z.files}, inputs=inputs)
    for root in ['raw_grid', 'hub_grid', 'native_integration']:
        for path in sorted((old_output/root).glob('*/query_predictions.npz')):
            folder = path.parent
            meta = study.read(folder/'complete.json')
            inputs = [path, folder/'complete.json', folder/'query_diagnostics.csv']
            with np.load(path) as z:
                support = z['support']
                predictions = {k: z[k] for k in z.files if k not in ['support', 'intact_reference']}
            if root == 'native_integration':
                if folder.name not in mapping:
                    raise ValueError('Unregistered frozen context matrix: '+folder.name)
                matrix_path = Path(mapping[folder.name])
                x = pd.read_csv(matrix_path, index_col=0).to_numpy(dtype=np.float64)
                truth = exact_probabilities(x, support)@x.T
                inputs.append(matrix_path)
            else:
                truth = predictions['context']
            family = meta.get('family', str(meta.get('semantic_level'))+'_'+str(meta.get('context_level')))
            pairs = [('fixed', 'context'), ('adaptive', 'fixed'), ('gate', 'adaptive')]
            if root == 'native_integration':
                pairs.append(('context', 'native'))
            yield dict(root=root, ident=folder.name, experiment='3.2', family=root+'_'+family,
                       draw=int(meta.get('draw', -1)), seed=int(meta.get('seed', -1)), pairs=pairs,
                       label='rule', support=support, truth=truth, predictions=predictions, inputs=inputs)


def _group_contrasts(groups):
    rows = []
    for key, bydraw in sorted(groups.items()):
        draws = sorted(bydraw)
        seedsets = [set(bydraw[d]) for d in draws]
        if any(s != seedsets[0] for s in seedsets):
            raise ValueError('Missing paired seeds across environment draws')
        seeds = sorted(seedsets[0])
        v = np.array([[bydraw[d][s] for s in seeds] for d in draws])
        result = computational_bootstrap(v)
        result['model_seeds'] = len([s for s in seeds if s >= 0])
        rows.append(dict(experiment=key[0], family=key[1], a=key[2], b=key[3], metric=key[4],
                         interpretation='negative favors a; paired environment/seed/episode resampling', **result))
    return correct_families(pd.DataFrame(rows), ['experiment', 'metric'])


def audit_earlier_statistics():
    """Executable boundary probes plus source-anchored historical code audit."""
    from .causal_evaluation import hierarchical_difference
    from .foundations_completion_math import paired_difference
    from .foundations_math import factorial_bootstrap
    frame = pd.DataFrame([dict(family=f, draw=-1, seed=0, item_id=str(i), cluster_id=str(i),
                               human=float(i), prediction=1., task='similarity', paper_selected=True)
                          for f in ['a', 'b'] for i in range(4)])
    rows = []
    for name, function in [('causal_evaluation.hierarchical_difference', hierarchical_difference),
                           ('foundations_completion_math.paired_difference', paired_difference)]:
        r = function(frame, 'a', 'b', draws=20)
        rows.append(dict(implementation=name, audit='executed_constant_prediction_regression',
                         observed_defined=bool(np.isfinite(r['difference'])), p_defined=bool(np.isfinite(r['p_centered_bootstrap'])),
                         defect=bool(not np.isfinite(r['difference']) and np.isfinite(r['p_centered_bootstrap']))))
    result = factorial_bootstrap(np.ones((4, 4)), *[np.ones((3, 4, 4))]*3, np.arange(4.), np.arange(4), draws=20)
    rows.append(dict(implementation='foundations_math.factorial_bootstrap', audit='executed_undefined_cell_regression',
                     observed_defined=bool(np.isfinite(result['interaction'])), p_defined=bool(np.isfinite(result.get('p_centered_bootstrap', np.nan))), defect=False))
    for name, finding, defect in [
        ('hybrid_improvements_analysis.computational_contrasts', 'fixed_2001_denominator_and_no_observed_or_replicate_guard', True),
        ('causal_evaluation.analyze', 'direct_environment_x_mechanism_quantile_without_empty_guard', True),
        ('foundations_finish_analysis.matched_information_interactions', 'observed_and_finite_draw_guards_present', False),
        ('causal_evaluation.holm', 'finite_only_correction_present_family_counts_not_reported', False),
    ]:
        rows.append(dict(implementation=name, audit=finding, observed_defined=None, p_defined=None, defect=defect))
    for row in rows:
        filename = study.ROOT/'semantic_retraining'/(row['implementation'].split('.')[0]+'.py')
        row.update(source=str(filename), source_sha256=io.sha(filename))
    return pd.DataFrame(rows)


def repair_statistics():
    folder = study.OUTPUT/'E/statistical_repair'
    report = study.REPORT/'E'
    report.mkdir(parents=True, exist_ok=True)
    if study.done(folder):
        _verify_sources(study.read(folder/'sources.json'))
        return pd.read_csv(report/'paired_computational_contrasts.csv')
    groups, saved_groups, audits, sources = {}, {}, [], {}
    for batch in historical_diagnostic_batches():
        study.budget()
        sources.update({str(p): io.sha(p) for p in batch['inputs']})
        original = pd.read_csv(batch['inputs'][2])
        frames = []
        for name, p in batch['predictions'].items():
            frame, audit = query_diagnostics(p, batch['truth'], batch['support'])
            frame[batch['label']] = name
            frames.append(frame)
            old_part = original[original[batch['label']].eq(name)]
            audits.append(dict(root=batch['root'], reference=batch['ident'], mechanism=name, **audit,
                               old_undefined_logloss=int((~np.isfinite(old_part.excess_logloss)).sum()),
                               new_undefined_logloss=int((~np.isfinite(frame.excess_logloss)).sum())))
        rebuilt = pd.concat(frames, ignore_index=True)
        destination = folder/'diagnostics'/batch['root']
        destination.mkdir(parents=True, exist_ok=True)
        rebuilt.to_csv(destination/(batch['ident']+'.csv.gz'), index=False)
        for a, b in batch['pairs']:
            for metric in METRICS:
                key = (batch['experiment'], batch['family'], a, b, metric)
                for target, data in [(groups, rebuilt), (saved_groups, original)]:
                    byseed = target.setdefault(key, {}).setdefault(batch['draw'], {})
                    if batch['seed'] in byseed:
                        raise ValueError('Duplicate frozen computational replicate')
                    byseed[batch['seed']] = paired_episodes(data, a, b, metric, batch['label'])
    guarded = _group_contrasts(saved_groups)
    repaired = _group_contrasts(groups)
    _, old_report = _historical()
    old_path = old_report/'paired_computational_contrasts.csv'
    sources[str(old_path)] = io.sha(old_path)
    old = pd.read_csv(old_path)
    keys = ['experiment', 'family', 'a', 'b', 'metric']
    old['experiment'] = old.experiment.astype(str)
    comparison = old.merge(guarded, on=keys, how='outer', suffixes=('_old', '_guarded'), validate='one_to_one', indicator=True)
    if not comparison['_merge'].eq('both').all():
        raise ValueError('Frozen computational test family changed')
    comparison = comparison.drop(columns='_merge').merge(repaired, on=keys, validate='one_to_one')
    guarded.to_csv(report/'guarded_saved_computational_contrasts.csv', index=False)
    repaired.to_csv(report/'paired_computational_contrasts.csv', index=False)
    comparison.to_csv(report/'computational_old_vs_new.csv', index=False)
    pd.DataFrame(audits).to_csv(report/'numerical_source_audit.csv', index=False)
    earlier = audit_earlier_statistics()
    earlier.to_csv(report/'earlier_statistics_audit.csv', index=False)
    sources.update(dict(zip(earlier.source, earlier.source_sha256)))
    io.freeze(folder/'sources.json', sources)
    undefined = ~np.isfinite(old.difference)
    nbad = int((undefined & np.isfinite(old.p_centered_bootstrap)).sum())
    detail = pd.DataFrame(audits)
    text = ('# Statistical Repair Report\n\n'
            f'Frozen contrasts: {len(old)}; undefined observed contrasts with numeric p-values: {nbad}. '
            f'Guarded saved comparisons still undefined: {int(guarded.difference.isna().sum())}; '
            f'after rebuilding diagnostics: {int(repaired.difference.isna().sum())}.\n\n'
            'The primary source is posterior-weighted exact targets just above one (float64 summation), '
            'making xlogy(1-target,1-target) undefined. The old prediction clip does not repair target entropy. '
            'New diagnostics convert to float64 first, validate probability bounds, clamp only deviations <=1e-12, '
            'then use xlogy for target entropy and cross entropy. Predictions use the frozen 1e-7 clip; support queries '
            'remain excluded. Unsupported contexts, gross out-of-range values, and nonfinite eligible predictions remain undefined.\n\n'
            f'Per-mechanism audit totals (targets repeated for each mechanism, NOT unique episodes): '
            f'roundoff target entries {int(detail.target_roundoff_clipped.sum())}; gross invalid targets '
            f'{int(detail.target_gross_invalid.sum())}; unsupported episodes {int(detail.unsupported_episodes.sum())}; '
            f'old undefined mechanism-episode losses {int(detail.old_undefined_logloss.sum())}; '
            f'new {int(detail.new_undefined_logloss.sum())}. See numerical_source_audit.csv for unaggregated counts.\n\n'
            'Inference uses finite bootstrap replicates only, records their denominator, and suppresses all inference '
            'when the observed estimate is undefined. Holm excludes undefined tests but retains every prespecified '
            'family row and both family sizes. Both guard-only and numerical-source repairs are published, alongside '
            'the frozen old table. Earlier causal hierarchical inference has the same undefined-observed defect; '
            'the completion wrapper and factorial implementation guard it. The earlier direct causal interaction '
            'path also lacks empty-replicate quantile protection. No historical implementation was changed.\n\n'
            'No model forward passes or training were needed. sources.json records all frozen predictions, matrices, '
            'diagnostics and audited code. Completion verifies generated report hashes and historical input hashes.\n')
    (report/'STATISTICAL_REPAIR_REPORT.md').write_text(text)
    study.finish(folder, extra_files=list((folder/'diagnostics').rglob('*.csv.gz'))+[report/name for name in ['guarded_saved_computational_contrasts.csv',
                 'paired_computational_contrasts.csv', 'computational_old_vs_new.csv', 'numerical_source_audit.csv',
                 'earlier_statistics_audit.csv', 'STATISTICAL_REPAIR_REPORT.md']], undefined_old_contrasts_with_numeric_p=nbad)
    return repaired


def _read_gate_items():
    from .hybrid_improvements_analysis import STATISTICAL_COLUMNS
    old_output, _ = _historical()
    families = {env+'_ISC64_'+component for env in ['human_original', 'human_unified', 'v6']
                for component in ('Q0_native',)+COMPONENTS}
    parts = []
    path = old_output/'statistics/all_items.csv.gz'
    for chunk in pd.read_csv(path, usecols=STATISTICAL_COLUMNS, chunksize=100000):
        selected = chunk[chunk.family.isin(families) & chunk.task.ne('phenomena')]
        if len(selected):
            parts.append(selected)
    return pd.concat(parts, ignore_index=True), path


def _adoption_computation(environment, component):
    old_output, _ = _historical()
    references = [j for j in study.references() if j['environment'] == environment and j['representation'] == 'ISC64']
    values, inputs = [], []
    for seed in SEEDS:
        j = next(j for j in references if j['seed'] == seed)
        application = old_output/'application'/j['id']/'query_diagnostics.csv'
        base = pd.read_csv(application)
        inputs.append(application)
        if component == 'I_adaptive':
            path = old_output/'native_integration'/j['id']/'query_diagnostics.csv'
            values.append(paired_episodes(pd.read_csv(path), 'adaptive', 'native', 'excess_brier', 'rule'))
            inputs.append(path)
        elif component.startswith('P_'):
            path = old_output/'evaluation'/(environment+'_'+component.removeprefix('P_')+f'_seed{seed}')/'query_diagnostics.csv'
            other = pd.read_csv(path)
            other['mechanism'] = component
            values.append(paired_episodes(pd.concat([base[base.mechanism.eq('Q0_native')], other]), component, 'Q0_native', 'excess_brier'))
            inputs.append(path)
        else:
            values.append(paired_episodes(base, component, 'Q0_native', 'excess_brier'))
    return computational_bootstrap(np.array(values)[None], seed=20261218), inputs


def audit_adoption():
    folder = study.OUTPUT/'E/adoption_audit'
    report = study.REPORT/'E'
    if study.done(folder):
        _verify_sources(study.read(folder/'sources.json'))
        return pd.read_csv(report/'adoption_gates.csv')
    report.mkdir(parents=True, exist_ok=True)
    inventory = outcome_inventory()
    inventory.to_csv(report/'original_outcome_inventory.csv', index=False)
    frame, item_path = _read_gate_items()
    sources = {str(item_path): io.sha(item_path)}
    rows, outcomes = [], []
    for environment in ['human_original', 'human_unified', 'v6']:
        for component in COMPONENTS:
            study.budget()
            a, b = environment+'_ISC64_'+component, environment+'_ISC64_Q0_native'
            part = behavioral_audit(frame, inventory, a, b)
            part['environment'], part['component'], part['experiment'] = environment, component, '3.2' if component == 'I_adaptive' else '3.3' if component.startswith('P_') else '3.1'
            computational, paths = _adoption_computation(environment, component)
            sources.update({str(p): io.sha(p) for p in paths})
            decision = adoption_decision(computational, part)
            rows.append(dict(environment=environment, component=component, **computational, **decision))
            outcomes.append(part)
    details = correct_families(pd.concat(outcomes, ignore_index=True), ['experiment', 'task', 'metric'])
    gates = pd.DataFrame(rows)
    # JSON lists in CSV keep dataset identities machine-readable.
    gates['failed_datasets'] = gates.failed_datasets.map(json.dumps)
    gates.to_csv(report/'adoption_gates.csv', index=False)
    details.to_csv(report/'adoption_outcomes.csv', index=False)
    _, old_report = _historical()
    old_path = old_report/'adoption_gates.csv'
    sources[str(old_path)] = io.sha(old_path)
    old = pd.read_csv(old_path)
    old.merge(gates, on=['environment', 'component'], how='outer', suffixes=('_frozen', '_new'), validate='one_to_one').to_csv(report/'adoption_old_vs_new.csv', index=False)
    io.freeze(folder/'sources.json', sources)
    (report/'ADOPTION_GATE_AUDIT.md').write_text(
        '# Adoption Gate Audit\n\n'
        f'{len(inventory)} original common228 items; {inventory.groupby(["task", "dataset"]).ngroups} task/dataset outcomes; '
        f'{len(details)} prespecified component/outcome/metric checks; {int(gates.eligible.sum())} eligible components.\n\n'
        'Expected outcomes are regenerated from original task definitions with the original item_table scorer, '
        'not inferred from Q1 or another available contrast table. Qualitative phenomena without human outcomes '
        'remain descriptive, not numerical noninferiority tests. Pearson and original paper statistics are checked '
        'for every original dataset. Primary directional paper statistics are retained, never replaced by correlations.\n\n'
        'The frozen gates remain: Brier difference <=-.001 and upper95<0; every behavioral lower95>-.05; '
        '>=90% shared-defined original items across BOTH mechanisms and ALL four paired seeds. Missing datasets '
        'or seeds fail coverage. Maximum available per-model coverage is not substituted for paired coverage. '
        'No new matrix draws are invented from network seeds. Paired cluster/seed resampling reuses original '
        'statistics and stable correlation moments.\n\n'
        'adoption_outcomes.csv lists each dataset, shared denominator, undefined comparison, reliable deterioration '
        '(upper95<-.05), noninferiority (lower95>-.05), or insufficient precision. adoption_gates.csv separates '
        'computational, behavioral, and coverage failures and lists responsible datasets. '
        'adoption_old_vs_new.csv preserves frozen decisions alongside reaudited decisions. '
        'Nonsignificance never counts as noninferiority; no criteria were relaxed.\n')
    study.finish(folder, extra_files=[report/name for name in ['original_outcome_inventory.csv', 'adoption_gates.csv',
                 'adoption_outcomes.csv', 'adoption_old_vs_new.csv', 'ADOPTION_GATE_AUDIT.md']])
    return gates


def _require_readout_preflight():
    path = study.OUTPUT/'preflight.json'
    if not path.exists():
        raise ValueError('Parent preflight required before readout training')
    record = study.read(path)
    if not record.get('passed', False):
        raise ValueError('Parent preflight has not passed')
    study.verify()


def run_readout(job):
    """Execute one explicitly scheduled small fit after verified parent preflight."""
    _require_readout_preflight()
    folder = Path(job['directory'])
    if study.done(folder):
        _verify_sources(study.read(folder/'sources.json'))
        return study.read(folder/'fit_information.json')
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_readouts import episodes, probabilities
    from .hybrid_improvements_application import behavior
    from .environment_interactions_recovery import RowwiseInference
    old_output, _ = _historical()
    j = next(j for j in study.references() if j['id'] == job['reference_id'])
    original = old_output/'application'/j['id']
    inputs = [Path(j['checkpoint']), Path(j['matrix']), original/'reconstruction.npz',
              original/'test_episodes.npz', original/'query_predictions.npz']
    sources = {str(p): io.sha(p) for p in inputs}
    matrix = pd.read_csv(j['matrix'], index_col=0)
    network, metadata = load_trained_model(Path(j['checkpoint']))
    if metadata['object_names'] != matrix.index.tolist() or metadata['task_names'] != matrix.columns.tolist():
        raise ValueError('Frozen reference identity mismatch')
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network.eval()
    torch.set_num_threads(1)
    x = matrix.to_numpy(dtype=np.float64)
    with np.load(original/'reconstruction.npz') as z:
        membership = x if job['membership'] == 'explicit' else z[job['membership']]
    with study.training_lock():
        train_s, _, train_y = episodes(x, 2048, 20261212)
        validation_s, _, validation_y = episodes(x, 512, 20261214)
        cp, _, _ = probabilities(network, train_s, x)
        vp, _, _ = probabilities(network, validation_s, x)
        readout, info = fit_readout(cp, membership, train_y, vp, validation_y, folder,
                                    seed=j['seed'], budget=study.budget)
    with np.load(original/'test_episodes.npz') as z:
        support, test_cp, truth = z['support'], z['native_posterior'], z['truth']
    with torch.no_grad():
        pred = readout(torch.as_tensor(test_cp, dtype=torch.float32), torch.as_tensor(membership, dtype=torch.float32)).sigmoid().numpy()
    label = 'E3_'+job['membership']
    results = {label: pred}
    with np.load(original/'query_predictions.npz') as z:
        for name in ['Q0_native', 'Q1_explicit', 'Q3_explicit'] if job['membership'] == 'explicit' else ['Q0_native', 'Q2_'+job['membership'], 'Q4_'+job['membership']]:
            results[name] = z[name]
    diagnostics = []
    for name, values in results.items():
        d, cal = stable_diagnostic(values, truth, support)
        d['mechanism'], cal['mechanism'] = name, name
        diagnostics.append(d)
        cal.to_csv(folder/(name+'_calibration.csv'), index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(folder/'query_diagnostics.csv', index=False)
    np.savez_compressed(folder/'query_predictions.npz', support=support, **results)
    np.savez_compressed(folder/'sampler_episodes.npz', train_support=train_s, train_labels=train_y,
                        validation_support=validation_s, validation_labels=validation_y)
    contrasts = [dict(a=label, b=name, metric=metric,
                      **computational_bootstrap(paired_episodes(pd.concat(diagnostics), label, name, metric)[None, None]))
                 for name in results if name != label for metric in METRICS]
    pd.DataFrame(contrasts).to_csv(folder/'computational_comparisons.csv', index=False)
    adapter = LearnedQueryAdapter(network, membership, readout)
    behavior(RowwiseInference(adapter), matrix, folder/'behavior', j['environment']+'_ISC64_'+label, j['seed'])
    _verify_sources(sources)
    io.freeze(folder/'sources.json', sources)
    info.update(frozen_semantic_encoder=True, frozen_context_network=True, no_human_supervision=True,
                no_analytical_dot_input=True, no_analytical_initialization=True,
                train_sampler_seed=20261212, validation_sampler_seed=20261214, test_sampler_seed=20261213,
                validation_used_for_selection=False, test_used_for_selection=False)
    info['behavioral_numerics'] = 'rowwise float32; same upstream scorer and 1e-5 tolerance; batch-partition invariant'
    io.atomic_json(folder/'fit_information.json', info)
    study.finish(folder, extra_files=list((folder/'behavior').rglob('*.*')), converged=info['converged'])
    return info


def primary_readout_comparison(seed_differences, convergence):
    """A primary comparison is four paired seeds, never one episode-only fit."""
    if set(seed_differences) != set(SEEDS):
        return dict(bootstrap_summary(np.nan, []), difference=np.nan, model_seeds=len(seed_differences),
                    status='missing_paired_seed', convergence_pass=False, analytical_superiority_interpretable=False)
    result = computational_bootstrap(np.array([seed_differences[s] for s in SEEDS])[None])
    converged = all(convergence.get(s, False) for s in SEEDS)
    return dict(result, convergence_pass=converged, analytical_superiority_interpretable=converged,
                convergence_interpretation='validated_plateau_not_global_optimum' if converged else
                'optimization_inconclusive_no_analytical_superiority_claim')


def readout_report():
    report = study.REPORT/'E'
    report.mkdir(parents=True, exist_ok=True)
    rows, completed = [], {}
    for job in readout_jobs():
        folder = Path(job['directory'])
        complete = (folder/'complete.json').exists()
        row = dict(id=job['id'], environment=job['environment'], seed=job['seed'], membership=job['membership'],
                   status='completed' if complete else 'awaiting_parent_preflight_or_scheduled_execution')
        if complete:
            study.done(folder)
            _verify_sources(study.read(folder/'sources.json'))
            row.update(study.read(folder/'fit_information.json'))
            completed[(job['environment'], job['membership'], job['seed'])] = (job, row)
        rows.append(row)
    pd.DataFrame(rows).to_csv(report/'independent_query_application_status.csv', index=False)
    comparisons = []
    for environment in ['human_unified', 'v6']:
        for membership in ['explicit', 'known', 'oof']:
            names = ['Q0_native', 'Q1_explicit', 'Q3_explicit'] if membership == 'explicit' else ['Q0_native', 'Q2_'+membership, 'Q4_'+membership]
            for baseline in names:
                for metric in METRICS:
                    differences, convergence = {}, {}
                    for seed in SEEDS:
                        record = completed.get((environment, membership, seed))
                        if record is not None:
                            job, info = record
                            diagnostic = pd.read_csv(Path(job['directory'])/'query_diagnostics.csv')
                            differences[seed] = paired_episodes(diagnostic, 'E3_'+membership, baseline, metric)
                            convergence[seed] = info['converged']
                    comparisons.append(dict(environment=environment, membership=membership, a='E3_'+membership,
                                            b=baseline, metric=metric, **primary_readout_comparison(differences, convergence)))
    correct_families(pd.DataFrame(comparisons), ['metric']).to_csv(report/'independent_query_comparisons.csv', index=False)
    (report/'INDEPENDENT_QUERY_APPLICATION.md').write_text(
        '# Independent Query Application\n\n'
        f'{sum(r["status"] == "completed" for r in rows)}/{len(rows)} readout jobs complete. '
        'Primary: unified human and V6, seeds0-3, explicit/known/OOF membership vectors. '
        'Original human and NOVA are not scheduled without a specific targeted replication need.\n\n'
        'The readout receives the learned context probability vector and query membership vector. '
        'It combines rank8 bilinear and trainable diagonal interactions with additive terms; '
        'parameters = 2*C*8+3*C+1. The diagonal starts random near zero, not the analytical solution. '
        'No analytical dot-product scalar, native query output, exact posterior, human outcome, or hidden CI state '
        'is supplied. The context and semantic networks are frozen. Known and OOF memberships reuse frozen decoders.\n\n'
        'Training uses exactly the prior2048 sampler episodes (seed20261212), with original generating-context '
        'membership supervision and support-query exclusions. Optimization is fixed at80 passes, Adam .01, '
        'weight_decay1e-4, batch128. Validation512 seed20261214 and test512 seed20261213 remain separate. '
        'Repeated episode presentations, updates, parameter count, and validation curves are recorded. '
        'No early stopping, human-based selection, or extra episode sweep. Validation convergence is the absolute '
        'BCE mean change between the last two20%-of-budget windows <=.001; this is a plateau diagnostic, '
        'not proof of a global optimum. Failed convergence is optimization-inconclusive and cannot support '
        'analytical superiority. Native, mathematical application and old mathematical recalibration predictions '
        'are reused on the same held-out episodes. Original behavioral scoring/parity is reused for completed jobs.\n\n'
        'independent_query_comparisons.csv contains four-seed primary computational contrasts; missing seeds '
        'leave inference undefined. Per-job episode-only contrasts are diagnostic, not primary inference. '
        'All four readouts must pass the validation convergence audit before an analytical-superiority '
        'interpretation is permitted, even if the numerical loss contrast is defined.\n\n'
        'No long fits are launched by run() unless explicitly requested; run_readout(job) independently requires '
        'parent preflight passed=true plus verified frozen sources/code, then the shared training lock and budget. '
        'Checkpoint identity includes all input arrays and optimization settings; optimizer and shuffle RNG resume '
        'exactly. The parent must profile a readout before accepting the provisional1.2-6 CPU-hour total estimate.\n')


def run(allow_training=False):
    """Resumable inexpensive repairs by default; fits are explicitly opt-in."""
    prepare()
    study.budget()
    repair_statistics()
    audit_adoption()
    if allow_training:
        for job in readout_jobs():
            run_readout(job)
    readout_report()
    study.budget()
