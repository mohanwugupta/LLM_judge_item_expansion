"""Additional instruction-model screen on the identical frozen local benchmark."""
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
import torch

from . import v6_followup as study
from .v6_followup_classifier import select_threshold, screening_metrics, benchmark


def run():
    benchmark()
    directory = study.REPORT / 'experiment6_instruction_extension'
    if study.complete(directory): return
    baseline = study.REPORT / 'experiment6'
    sample = pd.read_csv(baseline / 'benchmark_cells.csv')
    path = study.OUTPUT / 'external/qwen-small'
    sys.path.append('/private/tmp/iscci-v5-deps-20261207')
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(2)
    scored_path = directory / 'qwen_small_scores.csv'
    if scored_path.exists():
        scored = pd.read_csv(scored_path)
        if scored.cell_id.tolist() != sample.cell_id.tolist(): raise ValueError('Instruction benchmark cache identity changed')
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True); tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
        true = tokenizer.encode('True', add_special_tokens=False); false = tokenizer.encode('False', add_special_tokens=False)
        if len(true) != 1 or len(false) != 1: raise ValueError('Instruction True/False verbalizers require one token')
        scores = []; start = time.monotonic()
        for offset in range(0, len(sample), 8):
            part = sample.iloc[offset:offset+8]
            texts = [tokenizer.apply_chat_template([
                dict(role='system', content='Decide whether the property applies to the object. Answer only True or False.'),
                dict(role='user', content=f'Object: {r.name}. Category: {r.category}. Property: {r.description}.')],
                tokenize=False, add_generation_prompt=True) for r in part.itertuples()]
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors='pt')
            with torch.no_grad(): output = model(**inputs).logits[:, -1, [false[0], true[0]]].softmax(-1)[:, 1]
            scores.extend(output.tolist())
            if offset % 512 == 0: print(json.dumps(dict(stage='instruction_screen', completed=offset+len(part), total=len(sample))), flush=True)
        seconds = time.monotonic()-start
        scored = sample[['cell_id', 'split', 'state']].copy(); scored['score'] = scores
        scored.to_csv(scored_path, index=False)
        study.prior.io.freeze(directory / 'runtime_memory.json', dict(model='Qwen/Qwen2.5-0.5B-Instruct',
            revision='7ae557604adf67be50417f59c2c2f167def9a775', seconds=seconds, cells_per_second=len(sample)/seconds,
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            exhaustive_seconds=350*12715*seconds/len(sample), no_generated_tokens=True, no_paid_calls=True))
    development = scored[scored.split.eq('development') & scored.state.isin([2, 3])]
    threshold = select_threshold(development.state.eq(2), development.score)
    rows = []
    for split in ['development', 'test']:
        group = scored[scored.split.eq(split) & scored.state.isin([2, 3])]
        rows.append(dict(model='qwen2_5_0_5b_instruction', split=split, **screening_metrics(group.state.eq(2), group.score, threshold)))
        if split == 'test':
            p, r, t = precision_recall_curve(group.state.eq(2), group.score)
            pd.DataFrame(dict(precision=p, recall=r, threshold=np.r_[t, np.nan])).to_csv(directory / 'test_pr.csv', index=False)
            fpr, tpr, t = roc_curve(group.state.eq(2), group.score)
            pd.DataFrame(dict(false_positive_rate=fpr, true_positive_rate=tpr, threshold=t)).to_csv(directory / 'test_roc.csv', index=False)
    comparison = pd.concat([pd.read_csv(baseline / 'classifier_comparison.csv'), pd.DataFrame(rows)], ignore_index=True)
    comparison.to_csv(directory / 'all_three_classifier_comparison.csv', index=False)
    scored[scored.state.eq(4)].to_csv(directory / 'uncertain_proxy_cells.csv', index=False)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for name, root in [('deberta_nli', baseline), ('flan_t5_small', baseline), ('qwen_small', directory)]:
        pr = pd.read_csv(root / ('test_pr.csv' if root == directory else f'{name}_test_pr.csv'))
        roc = pd.read_csv(root / ('test_roc.csv' if root == directory else f'{name}_test_roc.csv'))
        axes[0].plot(pr.recall, pr.precision, label=name); axes[1].plot(roc.false_positive_rate, roc.true_positive_rate, label=name)
    axes[0].set(xlabel='Held-out proxy recall', ylabel='Precision'); axes[1].set(xlabel='False positive rate', ylabel='True positive rate')
    for ax in axes: ax.legend()
    for ext in ['png', 'pdf']: fig.savefig(directory / f'all_screeners.{ext}', dpi=200)
    plt.close(fig)
    (directory / 'RESULTS.md').write_text('# Three local model families\n\n' + comparison.to_markdown(index=False) + '\n\n'
        'Same frozen4000 cells, object-and-feature-disjoint partitions, thresholds selected on development only. '
        'Instruction model uses chat-formatted atomic applicability and normalized True/False next-token logits, not calibrated probability of ground truth. '
        'Uncertain Luna cells are preserved separately and never used to tune binary thresholds. '
        'No paid inference, feature-matrix edits, or cognitive training.\n')
    study.save_manifest(directory, [Path(__file__), baseline / 'manifest.json', *path.glob('*.safetensors'),
        *path.glob('*.json'), path / 'merges.txt'])
