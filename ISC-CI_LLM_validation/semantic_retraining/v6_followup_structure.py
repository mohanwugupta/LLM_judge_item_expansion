"""Higher-order descriptive controls without training cognitive models."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from . import v6_followup as study


def other_feature_prediction(values, feature, k=5, gram=None):
    x = np.asarray(values, dtype=np.float64)
    gram = x @ x.T if gram is None else gram
    dot = gram - np.outer(x[:, feature], x[:, feature])
    norms = np.sqrt(np.maximum(np.diag(dot), 0))
    cosine = np.divide(dot, norms[:, None]*norms[None, :], out=np.zeros_like(dot),
                       where=norms[:, None]*norms[None, :] > 0)
    np.fill_diagonal(cosine, -np.inf)
    neighbors = np.argsort(-cosine, axis=1, kind='stable')[:, :min(k, len(x)-1)]
    return x[neighbors, feature].mean(1)


def summarize_structure():
    directory = study.REPORT / 'higher_order_structure'
    if study.complete(directory): return
    matrices, objects, labels, _ = study.inputs()
    for path in sorted((study.OUTPUT / 'matrices').glob('null_*.csv')):
        matrices[path.stem] = pd.read_csv(path, index_col=0).astype(np.int8)
    rng = np.random.default_rng(study.SEED)
    selected = np.sort(rng.choice(len(labels), 64, replace=False))
    group_names = labels.task_id.map(study.grouped_feature_ids).to_numpy()
    selected_pairs = rng.integers(len(labels), size=(4096, 3))
    membership = []; covariance = []; conjunction = []
    for condition, matrix in matrices.items():
        x = matrix.to_numpy(float)
        gram = x @ x.T
        for feature in selected:
            y = x[:, feature]
            score = other_feature_prediction(x, feature, gram=gram)
            membership.append(dict(condition=condition, feature_id=matrix.columns[feature],
                prevalence=int(y.sum()), group=group_names[feature],
                auroc=roc_auc_score(y, score) if len(set(y)) == 2 else np.nan,
                average_precision=average_precision_score(y, score),
                protocol='Leave-one-object-out k5 retrieval using all OTHER features; no target leakage or tuned threshold'))
        a, b, c = selected_pairs.T
        centered = x-x.mean(0)
        conditional = centered.copy()
        for category in objects.category.unique():
            mask = objects.category.eq(category).to_numpy()
            conditional[mask] -= conditional[mask].mean(0)
        pair = pd.DataFrame(dict(group_a=group_names[a], group_b=group_names[b],
            cooccurrence=(x[:, a]*x[:, b]).mean(0), covariance=(centered[:, a]*centered[:, b]).mean(0),
            category_residual_covariance=(conditional[:, a]*conditional[:, b]).mean(0)))
        pair = pair[a != b]
        for (ga, gb), values in pair.groupby(['group_a', 'group_b']):
            covariance.append(dict(condition=condition, group_a=ga, group_b=gb, pairs=len(values),
                **values[['cooccurrence', 'covariance', 'category_residual_covariance']].mean().to_dict()))
        valid = (a != b) & (a != c) & (b != c)
        conjunction.append(dict(condition=condition, triples=int(valid.sum()),
            mean_conjunction=float((x[:, a[valid]]*x[:, b[valid]]*x[:, c[valid]]).mean())))
    pd.DataFrame(membership).to_csv(directory / 'other_feature_membership_predictability.csv', index=False)
    pd.DataFrame(covariance).to_csv(directory / 'grouped_feature_covariance.csv', index=False)
    pd.DataFrame(conjunction).to_csv(directory / 'triple_conjunction.csv', index=False)
    study.prior.io.freeze(directory / 'feature_sample.json', dict(seed=study.SEED,
        feature_ids=labels.feature_id.iloc[selected].tolist(), policy='Fixed64 feature IDs shared across all conditions; not selected by predictability or human behavior'))
    study.save_manifest(directory, [__file__])
