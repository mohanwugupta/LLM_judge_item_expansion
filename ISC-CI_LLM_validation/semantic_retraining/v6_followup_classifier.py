"""Held-out local applicability screening against explicitly labeled proxy cells."""
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
import torch

from . import v6_followup as study


def select_threshold(y, scores, recall=.95):
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    if not y.any() or not np.isfinite(scores).all(): raise ValueError('Finite development scores and positives required')
    eligible = [t for t in np.unique(scores) if (scores[y] >= t).mean() >= recall]
    return float(max(eligible))


def screening_metrics(y, scores, threshold):
    y = np.asarray(y, bool); scores = np.asarray(scores); predicted = scores >= threshold
    tp = int((y & predicted).sum()); fn = int((y & ~predicted).sum())
    fp = int((~y & predicted).sum()); tn = int((~y & ~predicted).sum())
    return dict(items=len(y), positives=int(y.sum()), threshold=threshold,
        sensitivity=tp / (tp + fn) if tp + fn else np.nan,
        specificity=tn / (tn + fp) if tn + fp else np.nan,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        recall=tp / (tp + fn) if tp + fn else np.nan,
        d_prime=float(norm.ppf((tp + .5) / (tp + fn + 1)) - norm.ppf((fp + .5) / (fp + tn + 1))),
        auroc=roc_auc_score(y, scores) if len(set(y)) == 2 else np.nan,
        average_precision=average_precision_score(y, scores) if y.any() else np.nan,
        forward_fraction=float(predicted.mean()), tp=tp, fp=fp, tn=tn, fn=fn)


def benchmark():
    directory = study.REPORT / 'experiment6'
    if study.complete(directory): return
    matrices, objects, labels, _ = study.inputs()
    parent, _ = study.prior.locations()
    states_path = study.prior.COLLECTION / 'association_state_codes.csv'
    states = pd.read_csv(states_path, index_col=0)
    base = matrices['v5_nli'].to_numpy(bool)
    i, j = np.where(states.to_numpy() >= 2)
    frame = pd.DataFrame(dict(object_index=i, feature_index=j, object_id=states.index[i],
        feature_id=states.columns[j], state=states.to_numpy()[i, j]))
    frame = study.heldout_split(frame, study.SEED)
    p = base.sum(0)
    frame['prevalence_bin'] = np.where(p[j] == 1, '1', np.where(p[j] < 4, '2-3', np.where(p[j] < 10, '4-9', '10+')))
    frame['task_id'] = labels.task_id.to_numpy()[j]
    frame['group'] = frame.task_id.map(study.grouped_feature_ids)
    categories = objects.category.to_numpy()
    source_category = np.stack([base[categories == c].any(0) for c in categories])
    frame['same_source_category'] = source_category[i, j]
    frame['stratum'] = (frame['split'] + ':' + frame.state.astype(str) + ':' + frame.prevalence_bin + ':' +
                        frame.group + ':' + frame.same_source_category.astype(str))
    eligible = frame[frame.split.isin(['train', 'development', 'test', 'uncertain'])].copy()
    # The sampler requires unique row IDs; feature IDs remain separate scientific identifiers.
    eligible['scientific_feature_id'] = eligible.feature_id
    eligible['feature_id'] = eligible.object_id + ':' + eligible.feature_id
    sample = study.stratified_feature_sample(eligible, 4000, study.SEED)
    sample['cell_id'] = sample.feature_id
    sample['feature_id'] = sample.scientific_feature_id
    sample['name'] = objects.original_name.to_numpy()[sample.object_index]
    sample['category'] = objects.category.to_numpy()[sample.object_index]
    sample['description'] = labels.description.to_numpy()[sample.feature_index]
    sample.to_csv(directory / 'benchmark_cells.csv', index=False)
    study.prior.io.freeze(directory / 'split_audit.json', dict(
        counts=sample.groupby(['split', 'state']).size().to_dict().__repr__(),
        policy='Objects and features independently partitioned50/25/25; only same-partition binary cells retained. Mixed partitions excluded. Uncertain not used for threshold/scoring.',
        proxy_labels=True, not_outside_k10_validation=True, no_test_threshold_tuning=True))
    sys.path.append('/private/tmp/iscci-v5-deps-20261207')
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM
    torch.set_num_threads(2)
    nli_cfg = json.loads((study.ROOT / 'configs/v5_consolidation_comparison_v3.json').read_text())
    models = [('deberta_nli', study.ROOT / nli_cfg['nli_directory']),
              ('flan_t5_small', study.OUTPUT / 'external/flan-t5-small')]
    timing = []; results = []; sources = [states_path, Path(__file__)]
    for name, model_path in models:
        path = directory / f'{name}_scores.csv'
        if path.exists():
            scored = pd.read_csv(path)
            if scored.cell_id.tolist() != sample.cell_id.tolist(): raise ValueError('Classifier cache changed benchmark identity')
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = (AutoModelForSequenceClassification if name == 'deberta_nli' else AutoModelForSeq2SeqLM).from_pretrained(
                model_path, local_files_only=True, use_safetensors=True).eval()
            if name == 'deberta_nli' and model.config.id2label != {0: 'contradiction', 1: 'entailment', 2: 'neutral'}:
                raise ValueError('NLI output identities changed')
            start = time.monotonic(); scores = []; uncertain = []
            for offset in range(0, len(sample), 16):
                part = sample.iloc[offset:offset + 16]
                if name == 'deberta_nli':
                    premise = [f'This is a {r.name}, a {r.category}.' for r in part.itertuples()]
                    hypothesis = [f'The {r.name} has the following property: {r.description}.' for r in part.itertuples()]
                    encoded = tokenizer(premise, hypothesis, padding=True, truncation=True, max_length=256, return_tensors='pt')
                    with torch.no_grad(): prob = model(**encoded).logits.softmax(-1)
                    scores.extend(prob[:, 1].tolist()); uncertain.extend(prob[:, 2].tolist())
                else:
                    texts = [f'Is this property applicable to this object? Object: {r.name}. Category: {r.category}. Property: {r.description}. Answer true or false.' for r in part.itertuples()]
                    encoded = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors='pt')
                    with torch.no_grad():
                        logits = model(**encoded, decoder_input_ids=torch.full((len(part), 1), model.config.decoder_start_token_id)).logits[:, 0]
                    yes = tokenizer.encode('true', add_special_tokens=False); no = tokenizer.encode('false', add_special_tokens=False)
                    if len(yes) != 1 or len(no) != 1: raise ValueError('True/false verbalizers must be single tokens')
                    scores.extend(logits[:, [no[0], yes[0]]].softmax(-1)[:, 1].tolist()); uncertain.extend([np.nan] * len(part))
                if offset % 512 == 0: print(json.dumps(dict(stage='local_classifier', model=name, completed=offset+len(part), total=len(sample))), flush=True)
            elapsed = time.monotonic() - start
            scored = sample[['cell_id', 'split', 'state']].copy(); scored['score'] = scores; scored['neutral_probability'] = uncertain
            scored.to_csv(path, index=False)
            timing.append(dict(model=name, seconds=elapsed, cells_per_second=len(sample)/elapsed,
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                exhaustive350x12715_seconds=350*12715*elapsed/len(sample), threads=2,
                weights_bytes=sum(p.stat().st_size for p in model_path.glob('*.safetensors'))))
            del model
        development = scored[scored.split.eq('development') & scored.state.isin([2, 3])]
        threshold = select_threshold(development.state.eq(2), development.score)
        for split in ['development', 'test']:
            group = scored[scored.split.eq(split) & scored.state.isin([2, 3])]
            results.append(dict(model=name, split=split, **screening_metrics(group.state.eq(2), group.score, threshold)))
            if split == 'test':
                precision, recall, thresholds = precision_recall_curve(group.state.eq(2), group.score)
                pd.DataFrame(dict(precision=precision, recall=recall, threshold=np.r_[thresholds, np.nan])).to_csv(directory / f'{name}_test_pr.csv', index=False)
                fpr, tpr, thresholds = roc_curve(group.state.eq(2), group.score)
                pd.DataFrame(dict(false_positive_rate=fpr, true_positive_rate=tpr, threshold=thresholds)).to_csv(directory / f'{name}_test_roc.csv', index=False)
        uncertain = scored[scored.state.eq(4)]
        uncertain.to_csv(directory / f'{name}_uncertain_proxy_cells.csv', index=False)
        sources += list(model_path.glob('*.safetensors')) + list(model_path.glob('*config.json'))
    pd.DataFrame(results).to_csv(directory / 'classifier_comparison.csv', index=False)
    if timing: pd.DataFrame(timing).to_csv(directory / 'runtime_memory.csv', index=False)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for name, _ in models:
        p = pd.read_csv(directory / f'{name}_test_pr.csv'); axes[0].plot(p.recall, p.precision, label=name)
        p = pd.read_csv(directory / f'{name}_test_roc.csv'); axes[1].plot(p.false_positive_rate, p.true_positive_rate, label=name)
    axes[0].set(xlabel='Recall against Luna proxy labels', ylabel='Precision'); axes[1].set(xlabel='False positive rate', ylabel='True positive rate')
    for ax in axes: ax.legend()
    for ext in ['png', 'pdf']: fig.savefig(directory / f'local_classifier_curves.{ext}', dpi=200)
    plt.close(fig)
    (directory / 'RESULTS.md').write_text('# Local applicability benchmark\n\n' + pd.DataFrame(results).to_markdown(index=False) + '\n\n'
        'Thresholds selected only on object-and-feature-disjoint development cells; test partitions evaluated once. '
        'Luna labels are proxies; unknown and uncertain cells never become binary ground truth. '
        'NLI neutral probability is preserved; Flan True/False has no calibrated uncertain class. '
        'NLI entailment from a name/category premise does not logically establish applicability: this is a screening benchmark, not verified reasoning. '
        'Flan XXL is not used: its roughly44GB float32 parameters alone exceed the small-model screening design; a small instruction model is deferred pending these throughput results. '
        'Exhaustive runtime extrapolates observed local throughput. K10 forwarding fractions cannot be assumed to generalize outside K10; '
        'any selective paid-verification cost must be reported as a sensitivity scenario, not a validated full-domain estimate. No paid calls.\n')
    study.save_manifest(directory, sources)
