"""B: frozen accessibility and target-excluded ISC40, never implicit training.

Preparation freezes targets/splits/costs without decoding or training. All training
uses the released native trainer, the shared lock, and the parent's budget/gate.
"""
from pathlib import Path
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study
from .foundations_math import compress, gram_embedding, object_folds, target_gram

SEEDS = (0, 1, 2, 3)
DRAWS = (0, 1)
FAMILIES = ('stratified', 'coherent', 'cross_category', 'matched_random')
DECODERS = ('linear', 'logistic', 'nonlinear')
PENALTIES = (.1, 1., 10.)
PARTITION_SEED = 2026121101


def _json(path, record):
    io.atomic_json(Path(path), record)


def _read(path):
    return json.loads(Path(path).read_text())


def _binary(values):
    x = np.asarray(values)
    if x.ndim != 2 or not np.isin(x, [0, 1]).all():
        raise ValueError('Finite binary object-by-feature matrix required')
    return x.astype(bool)


def leakage_audit(values, heldout, feature_ids, threshold=.9):
    """Remove direct, duplicate, near and inverse codes, not genuine relationships.

    Jaccard measures positive overlap (not agreement on abundant zeros). Inverse
    codes are tested separately. Residual max overlap/phi are descriptive, never
    outcome-dependent exclusion thresholds. IDs are matched only when exact.
    """
    x = _binary(values)
    ids = list(map(str, feature_ids)); targets = list(map(int, heldout))
    if len(ids) != x.shape[1] or len(set(ids)) != len(ids):
        raise ValueError('Unique feature identities required')
    if not targets or len(set(targets)) != len(targets) or min(targets) < 0 or max(targets) >= x.shape[1]:
        raise ValueError('Invalid heldout indices')
    if not 0 < threshold <= 1:
        raise ValueError('Invalid near-duplicate threshold')
    links = []; excluded = set(targets); overlaps = []
    for t in targets:
        y = x[:, t, None]
        intersection = (x & y).sum(0); union = (x | y).sum(0)
        jac = np.divide(intersection, union, out=np.zeros(x.shape[1]), where=union > 0)
        inverse_union = (x | ~y).sum(0)
        inverse = np.divide((x & ~y).sum(0), inverse_union,
                            out=np.zeros(x.shape[1]), where=inverse_union > 0)
        exact = np.all(x == y, axis=0); complement = np.all(x == ~y, axis=0)
        selected = exact | complement | (jac >= threshold) | (inverse >= threshold)
        selected[t] = True
        for j in np.flatnonzero(selected):
            reason = ('heldout' if j in targets else 'exact' if exact[j] else
                      'complement' if complement[j] or inverse[j] >= threshold else 'near')
            links.append(dict(target=ids[t], excluded=ids[j], reason=reason,
                              jaccard=float(jac[j]), inverse_jaccard=float(inverse[j])))
        excluded.update(np.flatnonzero(selected).tolist()); overlaps.append((t, jac, inverse))
    keep = sorted(set(range(x.shape[1])) - excluded); residual = []
    for t, jac, inverse in overlaps:
        a = x[:, keep].astype(float); y = x[:, t].astype(float)
        cov = ((a-a.mean(0)) * (y-y.mean())[:, None]).mean(0) if keep else np.array([])
        den = a.std(0) * y.std() if keep else np.array([])
        phi = np.divide(cov, den, out=np.zeros(len(keep)), where=den > 0)
        residual.append(dict(target=ids[t], retained_columns=len(keep),
                             max_jaccard=float(jac[keep].max()) if keep else None,
                             max_inverse_jaccard=float(inverse[keep].max()) if keep else None,
                             max_absolute_phi=float(abs(phi).max()) if keep else None))
    return dict(keep=keep, excluded=sorted(excluded), links=links, residual=residual,
                threshold=threshold, inventory_objects=len(x))


def excluded_dataset(matrix, assignments, auxiliary, heldout):
    """Reuse native auxiliary construction, mask leaking auxiliaries, rebuild pairs.

    Zero auxiliary columns preserve the native 5+n layout assumed by fit_semantic;
    masking them before TaskDataset construction removes their supervision AND
    their positive-pair sampling information. No original arrays are mutated.
    """
    from .unified_expansion import auxiliary_dataset
    from .training_adapter import TaskDataset
    if not set(heldout) <= set(matrix.columns):
        raise ValueError('Unknown heldout features')
    original = auxiliary_dataset(matrix, assignments, auxiliary)
    full = pd.DataFrame(original.values.copy(), index=matrix.index, columns=original.feature_ids)
    audit = leakage_audit(full.values, [full.columns.get_loc(f) for f in heldout], full.columns)
    semantic_excluded = [matrix.columns[i] for i in audit['excluded'] if i < matrix.shape[1]]
    retained = [c for c in matrix.columns if c not in semantic_excluded]
    if not retained:
        raise ValueError('No semantic information remains after leakage exclusion')
    masked = [full.columns[i] for i in audit['excluded'] if i >= matrix.shape[1]]
    # Object identity is already the ISC input. Conservatively remove auxiliary
    # name-output supervision, rather than letting it become an alternate code.
    identity = [c for c in full.columns if c.startswith('AUX:name:')]
    masked = list(dict.fromkeys(masked + identity))
    full.loc[:, masked] = 0
    permitted = retained + original.feature_ids[matrix.shape[1]:]
    frame = full[permitted]
    tasks = dict(zip(original.feature_ids, map(int, original.feature_tasks)))
    dataset = TaskDataset(frame, {c: tasks[c] for c in permitted}, 36)
    audit.update(semantic_excluded=semantic_excluded, semantic_retained=retained,
                 auxiliary_masked=masked, heldout=list(heldout),
                 identity_auxiliary_policy='All name-output columns masked; one-hot input unchanged',
                 target_sha256=hashlib.sha256(dataset.values.tobytes()+dataset.feature_tasks.tobytes()+dataset.pairs.tobytes()).hexdigest(),
                 exposure=dataset.exposure())
    return dataset, audit


def prevalence_bins(prevalence):
    return np.digitize(prevalence, [.05, .15, .35]).astype(int)


def feature_partitions(matrix, assignments, categories, draws=DRAWS, size=8):
    """Outcome-blind independent draws; matched controls preserve prevalence bins."""
    x = _binary(matrix.values); categories = np.asarray(categories)
    if len(categories) != len(matrix) or pd.isna(categories).any():
        raise ValueError('Aligned complete categories required')
    tasks = np.array([assignments[c] for c in matrix.columns]); counts = x.sum(0)
    eligible = np.flatnonzero((counts >= 4) & (counts <= len(x)-4))
    bins = prevalence_bins(x.mean(0)); rows = []
    if len(eligible) < 2*size:
        raise ValueError('Insufficient eligible features for disjoint matched controls')
    coherent_tasks = [t for t in sorted(set(tasks[eligible])) if (tasks[eligible] == t).sum() >= size]
    bridge = np.array([len(set(categories[x[:, j]])) for j in range(x.shape[1])])
    cross = eligible[bridge[eligible] >= 2]
    if not coherent_tasks or len(cross) < size:
        raise ValueError('Coherent or cross-category holdout scientifically infeasible')
    for draw in draws:
        rng = np.random.default_rng(PARTITION_SEED + int(draw)*1009)
        # Random permutation within each stratum, followed by balanced round robin.
        pools = [rng.permutation(eligible[bins[eligible] == k]).tolist() for k in range(4)]
        stratified = []
        while len(stratified) < size:
            for pool in pools:
                if pool and len(stratified) < size:
                    stratified.append(pool.pop())
        coherent = None; matched = None
        # Feasibility retries use matrix metadata only, never decoder outcomes.
        for task in rng.permutation(coherent_tasks):
            candidate = rng.choice(eligible[tasks[eligible] == task], size, replace=False)
            control = []; available = np.setdiff1d(eligible, candidate)
            for k in range(4):
                needed = int((bins[candidate] == k).sum()); pool = available[bins[available] == k]
                if len(pool) < needed:
                    break
                control.extend(rng.choice(pool, needed, replace=False).tolist())
            if len(control) == size:
                coherent, matched = candidate.tolist(), control
                break
        if coherent is None:
            raise ValueError('No prevalence-matched coherent control; retain feasibility evidence')
        for family, chosen in zip(FAMILIES, [stratified, coherent,
                                             rng.choice(cross, size, replace=False).tolist(), matched]):
            chosen = sorted(chosen)
            rows.append(dict(id=f'{family}_draw{draw}', family=family, draw=int(draw),
                             seed=PARTITION_SEED + int(draw)*1009,
                             features=matrix.columns[chosen].tolist(),
                             prevalence_bins=np.bincount(bins[chosen], minlength=4).tolist(),
                             matched_to=f'coherent_draw{draw}' if family == 'matched_random' else None,
                             task_ids=sorted(set(map(int, tasks[chosen])))))
    return rows


def nested_splits(object_ids, outer=5, inner=3, seed=20261211):
    ids = list(object_ids)
    if len(set(ids)) != len(ids):
        raise ValueError('Object identities must be unique')
    folds = []
    for fold, (train, test) in enumerate(object_folds(len(ids), outer, seed)):
        nested = [dict(train=train[a].tolist(), test=train[b].tolist())
                  for a, b in object_folds(len(train), inner, seed+fold+1)]
        folds.append(dict(train=train.tolist(), test=test.tolist(), inner=nested))
    return dict(object_ids=ids, seed=seed, folds=folds)


def _validate_splits(plan, n):
    if len(plan['object_ids']) != n or len(set(plan['object_ids'])) != n:
        raise ValueError('Invalid object split identities')
    test_rows = []
    for fold in plan['folds']:
        train, test = set(fold['train']), set(fold['test'])
        if train & test or train | test != set(range(n)):
            raise ValueError('Invalid outer split')
        inner_rows = []
        for inner in fold['inner']:
            a, z = set(inner['train']), set(inner['test'])
            if a & z or a | z != train or not a or not z:
                raise ValueError('Invalid inner split')
            inner_rows.extend(inner['test'])
        if sorted(inner_rows) != sorted(train):
            raise ValueError('Incomplete inner split coverage')
        test_rows.extend(fold['test'])
    if sorted(test_rows) != list(range(n)):
        raise ValueError('Incomplete outer split coverage')


def _decode_fit(x, y, test, family, penalty, seed, nonlinear_epochs):
    scaler = StandardScaler().fit(x)
    a, z = scaler.transform(x), scaler.transform(test)
    constant = np.ptp(y, axis=0) == 0
    prediction = np.broadcast_to(y.mean(0), (len(test), y.shape[1])).copy()
    varying = np.flatnonzero(~constant); iterations = []; captured = []
    parameters = (x.shape[1]+1)*len(varying)
    if len(varying):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if family == 'linear':
                model = Ridge(alpha=penalty, solver='lsqr', tol=1e-6).fit(a, y[:, varying])
                prediction[:, varying] = model.predict(z).reshape(len(z), -1)
            elif family == 'logistic':
                for j in varying:
                    model = LogisticRegression(C=1/penalty, max_iter=2000, tol=1e-6, solver='lbfgs', random_state=seed)
                    model.fit(a, y[:, j]); prediction[:, j] = model.predict_proba(z)[:, 1]
                    iterations.append(int(model.n_iter_.max()))
            elif family == 'nonlinear':
                model = MLPRegressor(hidden_layer_sizes=(16,), activation='tanh', solver='adam',
                                     alpha=penalty, batch_size=min(32, len(a)), learning_rate_init=.01,
                                     max_iter=nonlinear_epochs, tol=0., n_iter_no_change=nonlinear_epochs+1,
                                     early_stopping=False, random_state=seed)
                target = y[:, varying] if len(varying) > 1 else y[:, varying[0]]
                model.fit(a, target); prediction[:, varying] = model.predict(z).reshape(len(z), -1)
                iterations.append(int(model.n_iter_))
                parameters = (x.shape[1]+1)*16 + 17*len(varying)
            else:
                raise ValueError('Unknown decoder family')
            captured = [str(w.message) for w in caught]
    if family not in DECODERS:
        raise ValueError('Unknown decoder family')
    return np.clip(prediction, 0, 1), dict(family=family, penalty=float(penalty),
        parameters=parameters, train_objects=len(x), target_features=y.shape[1],
        constant_features=int(constant.sum()), iterations=iterations, warnings=captured), scaler.mean_


@threadpool_limits.wrap(limits=1)
def nested_decode(x, y, plan, family, penalties=PENALTIES, nonlinear_epochs=200):
    """Identical nested selection, train-only scaling, common paired splits.

    Select by inner prevalence-normalized Brier, using training-fold prevalence.
    Known-object scores use median selected regularization and a separately
    labelled full-object fit. No early stopping or outer-test selection occurs.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or x.shape[0] != len(y) or not np.isfinite(x).all():
        raise ValueError('Finite aligned decoder input required')
    _binary(y); _validate_splits(plan, len(x))
    if not penalties or any(p <= 0 for p in penalties):
        raise ValueError('Positive decoder penalties required')
    oof = np.full_like(y, np.nan); baseline = oof.copy(); fold_ids = np.full(len(x), -1)
    chosen = []; fits = []; means = []
    for fold_id, fold in enumerate(plan['folds']):
        train, test = np.array(fold['train']), np.array(fold['test'])
        scores = np.zeros(len(penalties)); weight = 0
        for inner_id, inner in enumerate(fold['inner']):
            a, z = np.array(inner['train']), np.array(inner['test'])
            p = (y[a].sum(0)+.5)/(len(a)+1); variance = p*(1-p)
            for k, penalty in enumerate(penalties):
                pred, info, _ = _decode_fit(x[a], y[a], x[z], family, penalty,
                                           plan['seed']+fold_id*100+inner_id, nonlinear_epochs)
                scores[k] += np.sum(np.mean((pred-y[z])**2/variance, axis=1))
                fits.append(dict(**info, outer=fold_id, inner=inner_id, role='selection'))
            weight += len(z)
        choice = int(np.argmin(scores/weight)); penalty = penalties[choice]; chosen.append(float(penalty))
        pred, info, mean = _decode_fit(x[train], y[train], x[test], family, penalty,
                                       plan['seed']+fold_id, nonlinear_epochs)
        oof[test] = pred; baseline[test] = y[train].mean(0); fold_ids[test] = fold_id
        means.append(mean.tolist()); fits.append(dict(**info, outer=fold_id, role='outer'))
    penalty = sorted(chosen)[len(chosen)//2]
    known, info, _ = _decode_fit(x, y, x, family, penalty, plan['seed'], nonlinear_epochs)
    fits.append(dict(**info, role='known_object_reconstruction'))
    return dict(oof=oof, known=known, baseline=baseline, fold=fold_ids,
                selected=chosen, fits=fits, outer_scaler_mean=means)


def reconstruction_metrics(y, prediction, baseline, feature_ids):
    """Per-feature proper scores, balanced metrics, finite coverage and calibration."""
    y = np.asarray(y, float); prediction = np.asarray(prediction, float); baseline = np.asarray(baseline, float)
    if y.shape != prediction.shape or y.shape != baseline.shape or y.shape[1] != len(feature_ids):
        raise ValueError('Reconstruction dimensions disagree')
    rows = []; calibration = []
    for j, name in enumerate(feature_ids):
        valid = np.isfinite(prediction[:, j]) & np.isfinite(y[:, j]) & np.isfinite(baseline[:, j])
        t, p, base = y[valid, j], np.clip(prediction[valid, j], 0, 1), baseline[valid, j]
        if not len(t):
            rows.append(dict(feature=name, coverage=0., status='undefined')); continue
        positive, negative = t == 1, t == 0
        balanced = bool(positive.any() and negative.any()); prevalence = float(t.mean())
        error = (p-t)**2; brier = float(error.mean()); base_brier = float(np.mean((base-t)**2))
        logp = np.clip(p, 1e-7, 1-1e-7); assigned = np.minimum((p*10).astype(int), 9)
        ece = 0.
        for k in range(10):
            use = assigned == k
            if use.any():
                gap = float(abs(p[use].mean()-t[use].mean())); ece += use.mean()*gap
                calibration.append(dict(feature=name, bin=k, n=int(use.sum()),
                                        prediction=float(p[use].mean()), observed=float(t[use].mean())))
        rows.append(dict(feature=name, coverage=float(valid.mean()), objects=len(t), status='defined',
            prevalence=prevalence, prevalence_bin=int(prevalence_bins(prevalence)), brier=brier,
            baseline_brier=base_brier, brier_skill=1-brier/base_brier if base_brier > 0 else np.nan,
            prevalence_normalized_brier=brier/(prevalence*(1-prevalence)) if balanced else np.nan,
            balanced_brier=float((error[positive].mean()+error[negative].mean())/2) if balanced else np.nan,
            balanced_accuracy=float(((p[positive] >= .5).mean()+(p[negative] < .5).mean())/2) if balanced else np.nan,
            auroc=float(roc_auc_score(t, p)) if balanced else np.nan,
            average_precision=float(average_precision_score(t, p)) if balanced else np.nan,
            log_loss=float(np.mean(-t*np.log(logp)-(1-t)*np.log1p(-logp))),
            calibration_error=ece, calibration_bias=float((p-t).mean())))
    return pd.DataFrame(rows), pd.DataFrame(calibration)


@threadpool_limits.wrap(limits=1)
def compression_controls(dataset, audit, seed):
    """Native semantic PCA/RP plus explicitly all-target information-matched controls."""
    semantic = dataset.values[:, :len(audit['semantic_retained'])].astype(float)
    # The existing task-conditioned Gram is the analytic sparse unfolding. Scaling
    # by pair count is common to all matched controls, including auxiliary targets.
    targets = dataset.values.astype(float)/np.sqrt(len(dataset.pairs))
    reps = dict(PCA64=compress(semantic, 'PCA'), RP64=compress(semantic, 'RP', seed=seed),
                SVD64=gram_embedding(target_gram(dataset.values, dataset.feature_tasks, dataset.pairs)),
                PCA64_matched=compress(targets, 'PCA'), RP64_matched=compress(targets, 'RP', seed=seed))
    digest = hashlib.sha256(dataset.values.tobytes()+dataset.feature_tasks.tobytes()+dataset.pairs.tobytes()).hexdigest()
    semantic_digest = hashlib.sha256(semantic.tobytes()).hexdigest()
    provenance = {k: semantic_digest if k in ('PCA64', 'RP64') else digest for k in reps}
    return {k: v.astype(np.float32) for k, v in reps.items()}, provenance


def geometry(values):
    x = np.asarray(values, float); centered = x-x.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False); energies = singular**2
    return dict(singular_values=singular.tolist(), effective_dimension=float(energies.sum()**2/(energies@energies))
                if (energies@energies) > 0 else 0., rank=int(np.linalg.matrix_rank(centered)),
                mean_norm=float(np.linalg.norm(x, axis=1).mean()))


def checkpoint_inventory(checkpoint):
    checkpoint = Path(checkpoint); parent = checkpoint.parent
    if parent.name.startswith('epoch_'):
        parent = parent.parent
    result = []
    for folder in sorted(parent.glob('epoch_*')):
        try:
            epoch = int(folder.name.split('_')[1])
        except ValueError:
            continue
        if 0 < epoch <= 40 and (folder/'model.pt').exists():
            result.append(dict(epoch=epoch, checkpoint=str(folder/'model.pt'),
                               history=str(parent/'learning_curves.csv')))
    return result


def query_application(memberships, recovered, supports, queries):
    """Exact context inference with exact vs recovered QUERY memberships.

    Supports use explicit contexts in BOTH conditions; this isolates application
    from context identification. It never trains CI on excluded properties.
    """
    x = _binary(memberships).astype(float); recovered = np.asarray(recovered, float)
    if recovered.shape != x.shape or not np.isfinite(recovered).all():
        raise ValueError('Aligned recovered context membership required')
    queries = np.asarray(queries, int)
    posterior = np.full((len(supports), x.shape[1]), np.nan)
    for i, support in enumerate(supports):
        support = np.asarray(support, int)
        if not len(support) or (support < 0).any() or (support >= len(x)).any():
            raise ValueError('Invalid support object')
        sizes = x.sum(0); compatible = x[support].all(0) & (sizes > 0)
        if len(set(support)) != len(support):
            raise ValueError('Support objects must be distinct')
        weights = np.zeros(x.shape[1])
        denominator = np.prod(sizes[compatible, None]-np.arange(len(support)), axis=1)
        weights[compatible] = 1/denominator
        if weights.sum() > 0:
            posterior[i] = weights/weights.sum()
    return dict(exact=posterior@x[queries].T, reconstructed=posterior@np.clip(recovered[queries], 0, 1).T,
                posterior=posterior, defined=np.isfinite(posterior).all(1))


def cost_estimate(fits, objects, outputs, patterns, seconds_per_epoch=None):
    # Native dense x/y + BCE diagnostics + parameters/Adam + conservative BLAS workspace.
    parameters = objects*64+36*16+80*128+128*outputs+outputs
    peak = int(8*patterns*(objects+36+outputs)+parameters*32+256_000_000)
    checkpoint = int(parameters*16+objects*64*4)
    return dict(new_isc40_fits=fits, objects=objects, outputs=outputs, patterns=patterns,
                estimated_peak_bytes=peak, estimated_disk_bytes=int(fits*(6*checkpoint+1_000_000)),
                estimated_cpu_hours=None if seconds_per_epoch is None else fits*40*seconds_per_epoch/3600,
                requires_measured_profile_before_full_fit=seconds_per_epoch is None,
                method='Actual retained target width/pair count; 5 milestone model+resume pairs; epoch1 profiling prefix; dense diagnostics allowance',
                no_ci_fits=True)


def _source_environments():
    """Read existing registries only; never call historical prepare() functions."""
    from . import foundations_study, unified_expansion
    base = unified_expansion.locations()[0]
    registry_path = foundations_study.OUTPUT/'registry_v2.json'
    registry = _read(registry_path); references = study.references(); rows = []
    for label, source in [('human_unified', 'human350'), ('v6', 'v6277')]:
        e = next(e for e in registry['environments'] if e['id'] == source)
        matrix_path = base/'semantic_matrices'/f'{source}.csv'
        label_path = base/'task_labels'/f'{source}.csv'
        aux_path = base/'objects'/('original350_aux.csv' if source == 'human350' else 'matched277_aux.csv')
        roster_path = base/'objects'/('original350.csv' if source == 'human350' else 'matched277.csv')
        matrix = pd.read_csv(matrix_path, index_col=0).astype(np.int8)
        labels = pd.read_csv(label_path); auxiliary = pd.read_csv(aux_path); roster = pd.read_csv(roster_path)
        if roster.object_id.tolist() != matrix.index.tolist():
            raise ValueError('Semantic roster identity differs')
        rows.append(dict(id=label, source_id=source, matrix=matrix,
            assignments=dict(zip(labels.feature_id, map(int, labels.task_id))), auxiliary=auxiliary,
            categories=roster.category.to_numpy(), common_indices=e['common_indices'], checkpoints=e['checkpoints'],
            source_paths=list(map(str, [registry_path, matrix_path, label_path, aux_path, roster_path])),
            references=[j for j in references if j['environment'] == label]))
    return rows


def _verify_manifest(record):
    from .causal_execution import _verify
    _verify(record['sources'])
    _verify(record['prepared_files'])


def prepare():
    """Freeze partitions, every exclusion, shared object folds and costs BEFORE outcomes."""
    output = study.OUTPUT/'B'; report = study.REPORT/'B'
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = output/'manifest.json'
    if path.exists():
        record = _read(path); _verify_manifest(record); return record
    environments = []; sources = {}; prepared = {}; counts = 0
    for e in _source_environments():
        folder = output/'inputs'/e['id']; folder.mkdir(parents=True, exist_ok=True)
        matrix = e['matrix']; indices = np.asarray(e['common_indices'], int)
        common = matrix.iloc[indices]; cats = np.asarray(e['categories'])[indices]
        partitions = feature_partitions(common, e['assignments'], cats)
        matrix.to_csv(folder/'semantic.csv'); e['auxiliary'].to_csv(folder/'auxiliary.csv', index=False)
        pd.DataFrame(dict(feature_id=list(e['assignments']), task_id=list(e['assignments'].values()))).to_csv(folder/'labels.csv', index=False)
        splits = nested_splits(common.index.tolist()); _json(folder/'splits.json', splits)
        _json(folder/'categories.json', dict(categories=cats.tolist(), common_indices=indices.tolist()))
        costs = []; prepared_partitions = []
        for partition in partitions:
            dataset, audit = excluded_dataset(matrix, e['assignments'], e['auxiliary'], partition['features'])
            partition_folder = folder/partition['id']; partition_folder.mkdir(exist_ok=True)
            _json(partition_folder/'exclusions.json', audit)
            np.savez_compressed(partition_folder/'targets.npz', values=dataset.values,
                                tasks=dataset.feature_tasks, pairs=dataset.pairs,
                                object_ids=np.array(dataset.object_ids, dtype=str), feature_ids=np.array(dataset.feature_ids, dtype=str))
            costs.append(cost_estimate(4, len(matrix), dataset.values.shape[1], len(dataset)))
            prepared_partitions.append(dict(**partition, directory=str(partition_folder),
                target_sha256=audit['target_sha256'], retained_semantic=len(audit['semantic_retained']),
                masked_auxiliary=len(audit['auxiliary_masked'])))
            counts += 4
        for p in folder.rglob('*'):
            if p.is_file():
                prepared[str(p)] = io.sha(p)
        for p in e['source_paths']+e['checkpoints']:
            sources[str(p)] = io.sha(Path(p))
        environments.append(dict(id=e['id'], directory=str(folder), partitions=prepared_partitions,
            common_indices=indices.tolist(), checkpoints=e['checkpoints'], references=e['references'], costs=costs,
            task_label_status='original_numeric_unnamed' if e['id'].startswith('human') else 'reconstructed_33class'))
    record = dict(version='B_heldout_v1', environments=environments, sources=sources, prepared_files=prepared,
        new_isc40_fits=counts, seeds=list(SEEDS), partition_draws=list(DRAWS), decoder_families=list(DECODERS),
        penalties=list(PENALTIES), width=64, isc_epochs=40, no_ci_training=True,
        selection_independent_of_behavior_and_decoder_outcomes=True,
        primary_comparisons=['ISC64 minus PCA64_matched', 'ISC64 minus SVD64', 'ISC64 minus RP64_matched',
                             'nonlinear minus linear accessibility gap', 'coherent minus matched_random'],
        interpretation='Untrained properties and object-disjoint decoder transfer; NOT unseen-concept encoding')
    io.freeze(path, record)
    pd.DataFrame([dict(environment=e['id'], partition=p['id'], **cost)
                  for e in environments for p, cost in zip(e['partitions'], e['costs'])]).to_csv(report/'cost_estimates.csv', index=False)
    pd.DataFrame(jobs(record)).to_csv(report/'job_manifest.csv', index=False)
    return record


def jobs(record=None):
    """Listdict contract for the parent deduplicated manifest (64 native fits)."""
    record = prepare() if record is None else record; rows = []; output = study.OUTPUT/'B'
    for e in record['environments']:
        for seed in SEEDS:
            for kind in ('frozen_diagnostics', 'trajectory'):
                ident = f"B_{e['id']}_{kind}_seed{seed}"
                rows.append(dict(id=ident, kind=kind, environment=e['id'], seed=seed,
                                 directory=str(output/kind/ident), new_native_fits=0))
        for p in e['partitions']:
            for seed in SEEDS:
                ident = f"B_{e['id']}_{p['id']}_seed{seed}"
                folder = output/'fits'/ident
                rows.append(dict(id=ident, kind='ISC40', environment=e['id'], partition=p['id'], draw=p['draw'],
                                 seed=seed, directory=str(folder), epochs=40, width=64, new_native_fits=1,
                                 target_sha256=p['target_sha256']))
                rows.append(dict(id=ident+'_decode', kind='heldout_decode', environment=e['id'],
                    partition=p['id'], draw=p['draw'], seed=seed, directory=str(output/'heldout_decode'/(ident+'_decode')),
                    dependency=ident, new_native_fits=0))
    return rows


def _environment(job):
    return next(e for e in prepare()['environments'] if e['id'] == job['environment'])


def _job_dataset(job):
    from .training_adapter import TaskDataset
    e = _environment(job); p = next(p for p in e['partitions'] if p['id'] == job['partition'])
    directory = Path(p['directory']); audit = _read(directory/'exclusions.json')
    with np.load(directory/'targets.npz', allow_pickle=False) as z:
        frame = pd.DataFrame(z['values'], index=z['object_ids'].tolist(), columns=z['feature_ids'].tolist())
        dataset = TaskDataset(frame, dict(zip(frame.columns, map(int, z['tasks']))), 36)
        if not np.array_equal(dataset.pairs, z['pairs']):
            raise ValueError('Prepared native pair sampling changed')
    return dataset, audit


def fit_job(job):
    """Internal native fit; caller must have passed parent preflight and cost gate."""
    folder = Path(job['directory'])
    if study.done(folder):
        return
    from .nova_training import fit_semantic
    dataset, audit = _job_dataset(job)
    _json(folder/'exclusions.json', audit)
    with study.training_lock():
        study.budget(); start = time.process_time()
        _, history = fit_semantic(dataset, job['seed'], epochs=40, directory=folder,
                                  milestones=(5, 10, 20, 30, 40))
        history.to_csv(folder/'learning_curves.csv', index=False)
        _json(folder/'fit_cost.json', dict(cpu_seconds_this_attempt=time.process_time()-start,
                                         target_sha256=audit['target_sha256'], schedule='native ISC40'))
        study.budget()
        study.finish(folder, extra_files=list(folder.glob('epoch_*/*')), kind='ISC40', seed=job['seed'])


def _training_cost_gate(job, record):
    """Measure a reusable native epoch1 prefix before authorizing the other39.

    Profile every new target width, not a CI timing or an unrelated architecture.
    Prefix model/Adam/RNG state remains in the eventual job directory. A projected
    study overrun stops with retained evidence, never silently reduces schedules.
    """
    from .nova_training import fit_semantic
    folder = Path(job['directory']); folder.mkdir(parents=True, exist_ok=True)
    if (folder/'complete.json').exists():
        return
    dataset, _ = _job_dataset(job); profile = folder/'resource_profile.json'
    if profile.exists():
        measured = _read(profile)
    else:
        estimate = cost_estimate(1, len(dataset.object_ids), dataset.values.shape[1], len(dataset))
        _json(folder/'pre_fit_estimate.json', estimate)
        limits = study.config()['resource_limits']; current = study.budget()
        if estimate['estimated_peak_bytes'] > limits['rss_bytes'] or current['disk_bytes']+estimate['estimated_disk_bytes'] > limits['disk_bytes']:
            raise ValueError('B actual-width memory/disk forecast exceeds shared safeguard')
        with study.training_lock():
            start = time.process_time()
            _, history = fit_semantic(dataset, job['seed'], epochs=1, directory=folder, milestones=(1,))
            elapsed = time.process_time()-start
            history.to_csv(folder/'profile_learning_curves.csv', index=False)
            measured = dict(cpu_seconds_epoch1_including_diagnostics=elapsed, retained_prefix='epoch_001/resume.pt',
                            conservative_remaining_isc40_cpu_seconds=39*elapsed,
                            estimate=cost_estimate(1, len(dataset.object_ids), dataset.values.shape[1], len(dataset), elapsed))
            _json(profile, measured)
    current = study.budget(); limits = study.config()['resource_limits']
    # The parent owns competing A/C/E allocations. Reserve no fictitious private
    # 48h allowance: compare this remaining job against shared consumed resources.
    remaining = measured['conservative_remaining_isc40_cpu_seconds']
    _json(folder/'budget_forecast.json', dict(shared_cpu_seconds=current['cpu_seconds'],
        next_fit_cpu_seconds=remaining, B_all_fits_upper_cpu_hours=record['new_isc40_fits']*40*
        measured['cpu_seconds_epoch1_including_diagnostics']/3600,
        shared_cpu_limit_hours=limits['cpu_hours'],
        completed_fit_count=len(list((study.OUTPUT/'B/fits').glob('*/complete.json')))))
    if current['cpu_seconds']+remaining > limits['cpu_hours']*3600:
        raise ValueError('B measured remaining native fit exceeds shared CPU safeguard; prefix retained')


def _hub(checkpoint):
    import torch
    from summarize_isc_training import hub
    return hub(torch.load(checkpoint, map_location='cpu', weights_only=True)).astype(np.float32)


def _full_dataset(e):
    from .unified_expansion import auxiliary_dataset
    folder = Path(e['directory']); matrix = pd.read_csv(folder/'semantic.csv', index_col=0)
    labels = pd.read_csv(folder/'labels.csv'); aux = pd.read_csv(folder/'auxiliary.csv')
    data = auxiliary_dataset(matrix, dict(zip(labels.feature_id, map(int, labels.task_id))), aux)
    return matrix, data


def _feature_metadata(e, features):
    folder = Path(e['directory']); matrix = pd.read_csv(folder/'semantic.csv', index_col=0)
    common = matrix.iloc[e['common_indices']]; labels = pd.read_csv(folder/'labels.csv').set_index('feature_id')
    categories = np.asarray(_read(folder/'categories.json')['categories']); rows = []
    taxonomy = study.ROOT.parent/'configs/stage1_collection/taxonomy_33_collection.json'
    families = {r['id']: r['family'] for r in _read(taxonomy)['classes']} if taxonomy.exists() else {}
    for feature in features:
        y = common[feature].to_numpy(bool); p = float(y.mean()); count = int(y.sum())
        categories_present, counts = np.unique(categories[y], return_counts=True)
        candidates = common.drop(columns=features).to_numpy(bool)
        union = (candidates | y[:, None]).sum(0)
        overlap = np.divide((candidates & y[:, None]).sum(0), union,
                            out=np.zeros(candidates.shape[1]), where=union > 0)
        task = int(labels.loc[feature, 'task_id'])
        entropy = -p*np.log2(p)-(1-p)*np.log2(1-p) if 0 < p < 1 else 0.
        family = families.get(task, 'unknown') if not e['id'].startswith('human') else 'original_numeric_unnamed'
        rows.append(dict(feature=feature, task_id=task, semantic_task_category=family,
            task_label_status=e['task_label_status'], cross_category=len(categories_present) > 1,
            taxonomic_task=family == 'Taxonomic Category' if family != 'original_numeric_unnamed' else None,
            category_count=len(categories_present), category_concentration=float(counts.max()/count) if count else np.nan,
            feature_redundancy=float(overlap.max()) if len(overlap) else 0.,
            context_information_bits=float(-np.log2(p)) if p > 0 else np.nan,
            query_entropy_bits=float(entropy), downstream_relevance=float(p*(1-p))))
    return pd.DataFrame(rows)


def _query_diagnostics(y, recovered, features, metadata, decoder, mode, scope):
    from .hybrid_improvements_readouts import episodes, exact_probabilities
    # Reuse the native capped/without-replacement sampler and exact posterior.
    count = study.config().get('readout_test_episodes', 512) if hasattr(study, 'config') else 32
    supports, generating, _ = episodes(y, count, 2026121107)
    posterior = exact_probabilities(y, supports); truth = posterior@y.T
    pred = posterior@np.clip(recovered, 0, 1).T
    rows = []
    for i in range(count):
        mask = np.ones(len(y), bool); mask[supports[i][supports[i] < len(y)]] = False
        for pathway, values in [('exact_memberships', truth[i]), ('reconstructed_memberships', pred[i])]:
            target = truth[i, mask]; p = np.clip(values[mask], 1e-7, 1-1e-7)
            entropy = -(target*np.log(np.maximum(target, 1e-30))+(1-target)*np.log(np.maximum(1-target, 1e-30)))
            # Latent membership is Bernoulli with success probability exact truth.
            brier = (p-target)**2+target*(1-target)
            loss = -target*np.log(p)-(1-target)*np.log1p(-p)
            rows.append(dict(**metadata, decoder=decoder, mode=mode, scope=scope, episode=i,
                pathway=pathway, generating_feature=features[generating[i]],
                query_brier=float(brier.mean()), query_brier_excess=float(np.mean((p-target)**2)),
                query_log_loss=float(loss.mean()), query_log_loss_excess=float(np.mean(loss-entropy)),
                defined_query_objects=int(mask.sum()), contexts=len(features),
                posterior_source='exact_support_memberships_uniform_prior',
                ci_supervision='none; no CI trained on excluded features'))
    return pd.DataFrame(rows)


def _diagnostic_bundle(job, e, representations, features, scope, partition, draw, finish=True):
    folder = Path(job['directory'])
    if study.done(folder):
        return
    matrix = pd.read_csv(Path(e['directory'])/'semantic.csv', index_col=0)
    ids = np.asarray(e['common_indices'], int); y = matrix.iloc[ids][features].to_numpy(float)
    plan = _read(Path(e['directory'])/'splits.json'); annotations = _feature_metadata(e, features)
    stats = []; calibrations = []; queries = []; losses = []; fit_records = []
    # Every representation gets exactly the same splits, decoder initialization
    # seeds, regularization candidates and fixed nonlinear update budget.
    for name, values in representations.items():
        if len(values) != len(y) or values.shape[1] != 64:
            raise ValueError('Common width64/object domain required')
        for decoder in DECODERS:
            metadata = dict(environment=e['id'], partition=partition, draw=draw,
                            seed=job['seed'], representation=name)
            destination = folder/f'{name}_{decoder}.npz'; info_path = folder/f'{name}_{decoder}_fits.json'
            study.budget()
            if destination.exists() and info_path.exists():
                with np.load(destination, allow_pickle=False) as saved:
                    result = {key: saved[key].copy() for key in saved.files}
            else:
                with study.training_lock():
                    study.budget(); start = time.process_time()
                    result = nested_decode(values, y, plan, decoder)
                    fit_info = dict(fits=result['fits'], outer_scaler_mean=result['outer_scaler_mean'],
                                    selected=result['selected'], cpu_seconds=time.process_time()-start,
                                    input_sha256=hashlib.sha256(np.asarray(values).tobytes()).hexdigest(),
                                    split_sha256=io.sha(Path(e['directory'])/'splits.json'))
                    _json(info_path, fit_info)
                    temporary = destination.with_name(destination.name+'.tmp.npz')
                    np.savez_compressed(temporary, **{key: result[key] for key in ['oof', 'known', 'baseline', 'fold']})
                    temporary.replace(destination); study.budget()
            fit_records.append(dict(**metadata, decoder=decoder, **_read(info_path)))
            for mode in ['oof', 'known']:
                pred = result[mode]
                baseline = result['baseline'] if mode == 'oof' else np.broadcast_to(y.mean(0), y.shape)
                frame, bins = reconstruction_metrics(y, pred, baseline, features)
                frame = frame.merge(annotations, on='feature', validate='one_to_one')
                for key, value in dict(**metadata, decoder=decoder, mode=mode, scope=scope).items():
                    frame[key] = value; bins[key] = value
                stats.append(frame); calibrations.append(bins)
                queries.append(_query_diagnostics(y, pred, features, metadata, decoder, mode, scope))
                if mode == 'oof':
                    variance = y.mean(0)*(1-y.mean(0)); error = (pred-y)**2
                    normalized = np.divide(error, variance, out=np.full_like(error, np.nan), where=variance > 0)
                    for i, object_id in enumerate(plan['object_ids']):
                        losses.append(dict(**metadata, decoder=decoder, scope=scope, object_id=object_id,
                                           brier=float(error[i].mean()), normalized_brier=float(np.nanmean(normalized[i]))))
                # The prevalence reference uses precisely the same training rows.
                if decoder == DECODERS[0] and name == next(iter(representations)):
                    base_frame, base_bins = reconstruction_metrics(y, baseline, baseline, features)
                    base_frame = base_frame.merge(annotations, on='feature', validate='one_to_one')
                    for key, value in {**metadata, 'representation': 'PREVALENCE', 'decoder': 'prevalence', 'mode': mode, 'scope': scope}.items():
                        base_frame[key] = value; base_bins[key] = value
                    stats.append(base_frame); calibrations.append(base_bins)
    pd.concat(stats, ignore_index=True).to_csv(folder/'reconstruction.csv', index=False)
    pd.concat(calibrations, ignore_index=True).to_csv(folder/'calibration.csv', index=False)
    pd.concat(queries, ignore_index=True).to_csv(folder/'query_diagnostics.csv', index=False)
    pd.DataFrame(losses).to_csv(folder/'object_losses.csv.gz', index=False)
    _json(folder/'decoder_fits.json', dict(records=fit_records, nonlinear_hidden=16, nonlinear_epochs=200,
        note='Constant targets bypass fitting. Fixed nonlinear exposure, not evidence of convergence or information absence.'))
    if finish:
        study.finish(folder, scope=scope, native_training=False)


def frozen_diagnostics(job):
    """Matched linear/logistic/nonlinear accessibility of already trained properties."""
    folder = Path(job['directory'])
    if study.done(folder):
        return
    e = _environment(job); matrix, dataset = _full_dataset(e)
    if len(e['checkpoints']) <= job['seed']:
        raise ValueError('Missing frozen ISC checkpoint; no substitute training allowed')
    audit = dict(semantic_retained=matrix.columns.tolist())
    reps, provenance = compression_controls(dataset, audit, job['seed'])
    reps['ISC64'] = _hub(e['checkpoints'][job['seed']])
    ids = e['common_indices']; reps = {name: values[ids] for name, values in reps.items()}
    targets = next(p['features'] for p in e['partitions'] if p['family'] == 'stratified' and p['draw'] == 0)
    _json(folder/'information_access.json', dict(provenance=provenance, targets_seen_during_representation_learning=True))
    _diagnostic_bundle(job, e, reps, targets, 'frozen', 'diagnostic', -1, finish=False)
    # Native query control is evaluated on its OWN original context inventory;
    # never mislabel its supervision as heldout-property recovery.
    _native_reference_queries(job, e, folder)
    study.finish(folder, scope='frozen_known_properties', native_training=False)


def _native_reference_queries(job, e, folder):
    import torch
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_readouts import episodes, exact_probabilities, probabilities
    rows = []
    for reference in e['references']:
        if reference['seed'] != job['seed']:
            continue
        matrix = pd.read_csv(reference['matrix'], index_col=0)
        network, meta = load_trained_model(Path(reference['checkpoint']))
        if list(matrix.index) != meta['object_names'] or matrix.columns.tolist() != meta['task_names']:
            raise ValueError('Native reference context identities changed')
        torch.set_num_threads(1)
        supports, _, _ = episodes(matrix.values, study.config()['readout_test_episodes'], 2026121108)
        posterior = exact_probabilities(matrix.values, supports); truth = posterior@matrix.values.T
        learned, _, native = probabilities(network, supports, matrix.values)
        explicit = learned@matrix.values.T
        for i in range(len(supports)):
            mask = np.ones(len(matrix), bool); mask[supports[i][supports[i] < len(matrix)]] = False
            t = truth[i, mask]
            for label, prediction in [('native_original_CI', native), ('explicit_learned_context', explicit), ('exact_original_inventory', truth)]:
                p = np.clip(prediction[i, mask], 1e-7, 1-1e-7)
                rows.append(dict(environment=e['id'], seed=job['seed'], representation=reference['representation'],
                    episode=i, pathway=label, scope='frozen_original_CI_supervised_inventory',
                    query_brier_excess=float(np.mean((p-t)**2)),
                    query_log_loss=float(np.mean(-t*np.log(p)-(1-t)*np.log1p(-p))),
                    contexts=matrix.shape[1], ci_supervision='historical original inventory; NOT heldout generalization'))
    pd.DataFrame(rows, columns=['environment', 'seed', 'representation', 'episode', 'pathway', 'scope',
        'query_brier_excess', 'query_log_loss', 'contexts', 'ci_supervision']).to_csv(folder/'native_query_diagnostics.csv', index=False)


def heldout_diagnostics(job, dependency):
    folder = Path(job['directory'])
    if study.done(folder):
        return
    if not study.done(Path(dependency['directory'])):
        raise ValueError('Heldout ISC40 dependency incomplete')
    e = _environment(job); dataset, audit = _job_dataset(job)
    reps, provenance = compression_controls(dataset, audit, job['seed'])
    checkpoint = Path(dependency['directory'])/'epoch_040/model.pt'
    reps['ISC64'] = _hub(checkpoint); ids = e['common_indices']
    reps = {name: values[ids] for name, values in reps.items()}
    _json(folder/'information_access.json', dict(provenance=provenance, target_sha256=audit['target_sha256'],
        primary_information_matched=['ISC64', 'PCA64_matched', 'SVD64', 'RP64_matched'],
        native_semantic_only_sensitivity=['PCA64', 'RP64'], ci_training=False))
    _diagnostic_bundle(job, e, reps, audit['heldout'], 'heldout', job['partition'], job['draw'])


@threadpool_limits.wrap(limits=1)
def trajectory(job):
    """Use only existing snapshots, no epoch/duration sweep or new learning."""
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    folder = Path(job['directory'])
    if study.done(folder):
        return
    e = _environment(job); matrix, _ = _full_dataset(e); ids = e['common_indices']
    checkpoints = checkpoint_inventory(e['checkpoints'][job['seed']])
    if not checkpoints:
        raise ValueError('No existing trajectory snapshots found; retain as missing, do not retrain')
    reps = {}; rows = []; spectra = []; reference = pdist(matrix.iloc[ids].values, 'cosine')
    for snapshot in checkpoints:
        study.budget(); values = _hub(snapshot['checkpoint'])[ids]; epoch = snapshot['epoch']
        reps[f'ISC64_epoch{epoch:03d}'] = values; diagnostics = geometry(values)
        curve = pd.read_csv(snapshot['history']) if Path(snapshot['history']).exists() else pd.DataFrame()
        loss = np.nan
        if not curve.empty and 'epoch' in curve and 'true_bce' in curve:
            match = curve[curve.epoch == epoch]
            if len(match):
                loss = float(match.true_bce.iloc[0])
        distance = pdist(values, 'cosine'); mask = np.isfinite(reference) & np.isfinite(distance)
        rows.append(dict(environment=e['id'], seed=job['seed'], epoch=epoch,
            training_loss=loss, training_loss_status='recorded' if np.isfinite(loss) else 'not_recorded_in_source_history',
            effective_dimension=diagnostics['effective_dimension'], rank=diagnostics['rank'],
            mean_norm=diagnostics['mean_norm'], raw_geometry_spearman=float(spearmanr(reference[mask], distance[mask]).statistic),
            checkpoint=snapshot['checkpoint']))
        spectra.extend(dict(environment=e['id'], seed=job['seed'], epoch=epoch, mode=j, singular_value=s)
                       for j, s in enumerate(diagnostics['singular_values']))
    targets = next(p['features'] for p in e['partitions'] if p['family'] == 'stratified' and p['draw'] == 0)
    _diagnostic_bundle(job, e, reps, targets, 'trajectory', 'diagnostic', -1, finish=False)
    pd.DataFrame(rows).to_csv(folder/'learning_trajectories.csv', index=False)
    pd.DataFrame(spectra).to_csv(folder/'singular_spectrum.csv', index=False)
    _json(folder/'snapshot_inventory.json', dict(snapshots=checkpoints, new_training=False,
        missing_epochs=[epoch for epoch in [5, 10, 20, 30, 40] if epoch not in [s['epoch'] for s in checkpoints]]))
    study.finish(folder, scope='existing_checkpoint_trajectories', native_training=False)


def _paired_contrasts(losses, draws=2000):
    """Paired hierarchical uncertainty across feature draws, seeds and objects."""
    rows = []; rng = np.random.default_rng(2026121123)
    if losses.empty:
        return pd.DataFrame(columns=['environment', 'partition_family', 'decoder', 'comparison', 'difference', 'ci_low', 'ci_high'])
    losses = losses[losses.scope == 'heldout'].copy()
    losses['partition_family'] = losses.partition.str.replace(r'_draw\d+$', '', regex=True)
    for keys, group in losses.groupby(['environment', 'partition_family', 'decoder']):
        for control in ['PCA64_matched', 'SVD64', 'RP64_matched']:
            a = group[group.representation == 'ISC64']; z = group[group.representation == control]
            joined = a.merge(z, on=['draw', 'seed', 'object_id'], suffixes=('_isc', '_control'), validate='one_to_one')
            if joined.empty:
                continue
            ds = sorted(joined.draw.unique()); ss = sorted(joined.seed.unique()); objects = sorted(joined.object_id.unique())
            index = pd.MultiIndex.from_product([ds, ss, objects], names=['draw', 'seed', 'object_id'])
            for metric in ['brier', 'normalized_brier']:
                delta = joined.set_index(['draw', 'seed', 'object_id'])[metric+'_isc']-joined.set_index(['draw', 'seed', 'object_id'])[metric+'_control']
                data = delta.reindex(index).to_numpy().reshape(len(ds), len(ss), len(objects))
                complete = bool(np.isfinite(data).all()); observed = float(data.mean()) if complete else np.nan
                sampled = []
                if complete:
                    for _ in range(draws):
                        sample = data[np.ix_(rng.integers(len(ds), size=len(ds)), rng.integers(len(ss), size=len(ss)),
                                             rng.integers(len(objects), size=len(objects)))]
                        sampled.append(float(sample.mean()))
                finite = np.asarray(sampled); finite = finite[np.isfinite(finite)]
                rows.append(dict(environment=keys[0], partition_family=keys[1], decoder=keys[2],
                    comparison='ISC64_minus_'+control, metric=metric, difference=observed,
                    ci_low=float(np.quantile(finite, .025)) if len(finite) else np.nan,
                    ci_high=float(np.quantile(finite, .975)) if len(finite) else np.nan,
                    p_centered_bootstrap=float((1+np.sum(abs(finite-observed) >= abs(observed)))/(1+len(finite))) if len(finite) else np.nan,
                    valid_bootstrap_draws=len(finite), partition_draws=len(ds), seeds=len(ss), shared_objects=len(objects),
                    replication_status='two_draw_four_seed' if len(ds) == 2 and len(ss) == 4 else 'incomplete_exploratory'))
    result = pd.DataFrame(rows)
    if not result.empty:
        from .causal_evaluation import holm
        result['holm_p'] = result.groupby(['environment', 'metric']).p_centered_bootstrap.transform(lambda p: holm(p.values))
    return result


def stratified_reconstruction(frame):
    """Descriptive metadata-only strata; repeated seeds are not feature replicates.

    Boundaries are fixed, left-closed, never estimated from decoding performance.
    Preserve unknown taxonomy/missing metadata instead of assigning a false class.
    """
    keys = ['scope', 'environment', 'partition_family', 'representation', 'decoder', 'mode', 'task_label_status']
    measures = ['stratum', 'stratum_bin', 'mean_balanced_brier', 'mean_brier_skill',
                'feature_count', 'feature_draw_count', 'seed_count', 'draw_count', 'score_rows',
                'defined_balanced_brier_rows', 'defined_skill_rows']
    if frame.empty:
        return pd.DataFrame(columns=keys+measures)
    if not {'feature', 'balanced_brier', 'brier_skill'} <= set(frame):
        raise ValueError('Feature identities and balanced Brier/skill scores required')
    f = frame.copy()
    f['partition_family'] = f.get('partition', pd.Series('unknown', index=f.index)).astype(str).str.replace(r'_draw\d+$', '', regex=True)
    for key in keys:
        if key not in f:
            f[key] = 'unknown'
    def numeric(name):
        values = pd.to_numeric(f.get(name, pd.Series(np.nan, index=f.index)), errors='coerce')
        return values.where(np.isfinite(values))
    def fixed_bins(name, edges, labels):
        return pd.cut(numeric(name), [-np.inf]+edges+[np.inf], labels=labels,
                      right=False).astype(object).fillna('missing')
    def flag(value):
        if pd.isna(value):
            return 'unknown'
        text = str(value).lower()
        return 'yes' if text in ('true', '1', '1.0') else 'no' if text in ('false', '0', '0.0') else 'unknown'
    taxonomic = f.get('taxonomic_task', pd.Series(None, index=f.index, dtype=object)).map(flag)
    cross = f.get('cross_category', pd.Series(None, index=f.index, dtype=object)).map(flag)
    taxonomic = taxonomic.map({'yes': 'taxonomic', 'no': 'non_taxonomic', 'unknown': 'unknown_task'})
    cross = cross.map({'yes': 'cross_category', 'no': 'within_category', 'unknown': 'unknown_membership'})
    strata = dict(
        prevalence=fixed_bins('prevalence', [.05, .15, .35], ['[0,0.05)', '[0.05,0.15)', '[0.15,0.35)', '[0.35,1]']),
        semantic_task_category=f.get('semantic_task_category', pd.Series('unknown', index=f.index)).fillna('unknown').astype(str),
        semantic_task_id=numeric('task_id').map(lambda x: str(int(x)) if pd.notna(x) else 'missing'),
        taxonomic_vs_cross_category=taxonomic+'_'+cross,
        redundancy=fixed_bins('feature_redundancy', [.5, .9], ['[0,0.5)', '[0.5,0.9)', '[0.9,1]']),
        context_information=fixed_bins('context_information_bits', [1., 2., 4.], ['[0,1)', '[1,2)', '[2,4)', '[4,inf)']),
        downstream_relevance=fixed_bins('downstream_relevance', [.05, .15, .225],
            ['[0,0.05)', '[0.05,0.15)', '[0.15,0.225)', '[0.225,0.25]']))
    f['balanced_brier'] = numeric('balanced_brier'); f['brier_skill'] = numeric('brier_skill')
    f['seed'] = numeric('seed'); f['draw'] = numeric('draw')
    rows = []
    for dimension, labels in strata.items():
        grouped = f.assign(stratum_bin=labels).groupby(keys+['stratum_bin'], dropna=False, sort=True)
        for group, part in grouped:
            valid_draws = part[part.draw.ge(0)]
            rows.append(dict(zip(keys+['stratum_bin'], group), stratum=dimension,
                mean_balanced_brier=float(part.balanced_brier.mean()), mean_brier_skill=float(part.brier_skill.mean()),
                feature_count=int(part.feature.nunique()),
                feature_draw_count=len(valid_draws[['draw', 'feature']].drop_duplicates()),
                seed_count=int(part.loc[part.seed.ge(0), 'seed'].nunique()), draw_count=int(valid_draws.draw.nunique()),
                score_rows=len(part), defined_balanced_brier_rows=int(part.balanced_brier.notna().sum()),
                defined_skill_rows=int(part.brier_skill.notna().sum())))
    return pd.DataFrame(rows, columns=keys+measures)


def decoder_convergence(records):
    """Flatten existing fit diagnostics; warnings/iteration counts are not accuracy gates."""
    keys = ['scope', 'job_id', 'environment', 'partition', 'draw', 'seed', 'representation', 'decoder']
    columns = keys+['role', 'outer', 'inner', 'penalty', 'parameters', 'train_objects', 'target_features',
        'constant_features', 'iterations', 'iterations_max', 'warning_count', 'warnings',
        'optimization_status', 'interpretation']
    rows = []
    for record in records:
        metadata = {key: record.get(key) for key in keys}
        for fit in record.get('fits', []):
            iterations = fit.get('iterations', []) or []; messages = fit.get('warnings', []) or []
            largest = max(iterations) if iterations else np.nan
            all_constant = fit.get('target_features', 0) > 0 and fit.get('constant_features') == fit.get('target_features')
            if all_constant:
                status = 'constant_targets_no_fit'
            elif record['decoder'] == 'nonlinear':
                status = 'fixed_budget_convergence_unverified'
            elif messages:
                status = 'warning_reported'
            elif record['decoder'] == 'logistic' and iterations:
                status = 'optimizer_stopped_before_cap' if largest < 2000 else 'iteration_cap_reached'
            else:
                status = 'solver_termination_not_recorded'
            rows.append(dict(metadata, **{key: fit.get(key) for key in
                ['role', 'outer', 'inner', 'penalty', 'parameters', 'train_objects', 'target_features', 'constant_features']},
                iterations=json.dumps(iterations), iterations_max=largest, warning_count=len(messages),
                warnings=json.dumps(messages), optimization_status=status,
                interpretation='Fixed-budget MLP; undertraining remains possible; failure does not prove information absence.'
                    if record['decoder'] == 'nonlinear' else 'Optimizer termination does not establish representation sufficiency.'))
    return pd.DataFrame(rows, columns=columns)


def collate():
    """Source tables and a numerical report fragment; never manufactures completion."""
    output = study.OUTPUT/'B'; report = study.REPORT/'B'; report.mkdir(parents=True, exist_ok=True)
    tables = ['reconstruction.csv', 'calibration.csv', 'query_diagnostics.csv', 'native_query_diagnostics.csv',
              'learning_trajectories.csv', 'singular_spectrum.csv', 'object_losses.csv.gz']
    frames = {}
    for name in tables:
        paths = [p for p in output.glob(f'*/*/{name}') if (p.parent/'complete.json').exists()]
        nonempty = []
        for path in paths:
            try:
                frame = pd.read_csv(path)
                if len(frame):
                    nonempty.append(frame)
            except pd.errors.EmptyDataError:
                continue
        frame = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
        frames[name] = frame
        if nonempty:
            frame.to_csv(report/name, index=False)
    losses = frames['object_losses.csv.gz']
    if not losses.empty:
        _paired_contrasts(losses, study.config().get('bootstrap_draws', 2000)).to_csv(report/'paired_contrasts.csv', index=False)
    reconstruction = frames['reconstruction.csv']
    if not reconstruction.empty:
        stratified_reconstruction(reconstruction).to_csv(report/'stratified_reconstruction.csv', index=False)
    fit_records = []
    for path in sorted(output.glob('*/*/decoder_fits.json')):
        if (path.parent/'complete.json').exists():
            scope = {'frozen_diagnostics': 'frozen', 'heldout_decode': 'heldout', 'trajectory': 'trajectory'}[path.parent.parent.name]
            fit_records.extend(dict(record, scope=scope, job_id=path.parent.name) for record in _read(path)['records'])
    convergence = decoder_convergence(fit_records)
    if not convergence.empty:
        convergence.to_csv(report/'decoder_convergence.csv', index=False)
    record = prepare(); entries = jobs(record)
    complete = [j for j in entries if (Path(j['directory'])/'complete.json').exists()]
    pending = [j['id'] for j in entries if j not in complete]
    summary = [f'# Held-Out Information Results', '',
        f"Completed {len(complete)}/{len(entries)} jobs; {sum(j['kind'] == 'ISC40' for j in complete)}/{record['new_isc40_fits']} native ISC40 fits.",
        'Pending jobs remain pending, not scientific feasibility stops. No CI retraining is performed.', '']
    f = frames['reconstruction.csv']
    if not f.empty:
        subset = f[(f['mode'] == 'oof') & f.representation.ne('PREVALENCE')]
        summary.append('## Numerical Findings')
        for key, part in subset.groupby(['scope', 'environment', 'representation', 'decoder']):
            summary.append(f"- {' / '.join(key)}: mean feature Brier {part.brier.mean():.6f}; balanced Brier {part.balanced_brier.mean():.6f}; {len(part)} feature/seed/draw scores.")
        summary.extend(['', 'Means are descriptive, not independent tests. Paired hierarchical estimates are in paired_contrasts.csv; incomplete replication is labelled exploratory.'])
        summary.append('Metadata-defined prevalence/task/taxonomic-cross-category/redundancy/information/relevance summaries are in stratified_reconstruction.csv; feature, seed and intervention-draw counts are reported separately.')
        if not convergence.empty:
            summary.append(f"Decoder diagnostics: {len(convergence)} recorded fits; {int(convergence.warning_count.sum())} recorded warnings. See decoder_convergence.csv. Fixed-budget nonlinear fits are convergence-unverified, not evidence against undertraining.")
    else:
        summary.append('No decoder outcomes have been computed yet; preparation is not a result.')
    summary.extend(['', '## Limitations',
        'One-hot ISC learns the complete known object inventory. Object-disjoint decoder transfer does not establish encoding of unseen concepts.',
        'Frozen diagnostics saw the target properties; only scope=heldout measures untrained properties. Name-output auxiliaries are masked in target-excluded fits, leaking size/category outputs are masked, and object-task pairs are rebuilt from permitted targets.',
        'Nonlinear decoding uses a small fixed-budget tanh MLP. Poor decoding does not establish information absence; recorded iterations/warnings must be inspected for optimization limitations.',
        'Matched random controls match coherent subsets in prevalence bins, not exact counts or cross-category structure. Cross-category comparisons are stratified/descriptive, not a uniquely selective causal intervention.',
        'Exact-support query application isolates query membership recovery. Historical native CI is reported on its separate original supervised inventory and is not heldout generalization.',
        'Only two independent feature draws are used; seeds are not additional environmental replications. NOVA training is deferred, not scientifically infeasible.', ''])
    text = '\n'.join(summary)
    (report/'RESULTS.md').write_text(text)
    (report/'EXPERIMENT_2_1C_HELD_OUT_INFORMATION.md').write_text(text)
    _json(output/'progress.json', dict(complete_jobs=len(complete), total_jobs=len(entries), pending=pending))
    if not pending:
        study.finish(output, extra_files=[Path(j['directory'])/'complete.json' for j in entries], complete=True)


@threadpool_limits.wrap(limits=1)
def run(allow_training=False, ident=None):
    """External entry point; default runs only pending inexpensive/frozen work."""
    if allow_training:
        study.verify()
    record = prepare(); entries = jobs(record)
    if ident is not None:
        entries = [j for j in entries if j['id'] == ident]
        if not entries:
            raise ValueError('Unknown B job')
    for job in entries:
        study.budget()
        if job['kind'] == 'ISC40':
            if allow_training:
                _training_cost_gate(job, record); fit_job(job)
        elif job['kind'] == 'frozen_diagnostics':
            frozen_diagnostics(job)
        elif job['kind'] == 'trajectory':
            trajectory(job)
        elif job['kind'] == 'heldout_decode':
            dependency = next(j for j in jobs(record) if j['id'] == job['dependency'])
            if (Path(dependency['directory'])/'complete.json').exists():
                heldout_diagnostics(job, dependency)
        study.budget()
    collate()
    return record
