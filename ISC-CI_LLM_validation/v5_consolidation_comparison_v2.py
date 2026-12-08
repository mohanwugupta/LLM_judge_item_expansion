#!/usr/bin/env python3
"""Conservative safety extension; retain the first comparison and NLI cache intact."""
from functools import lru_cache
import json
from pathlib import Path
import re
from unittest.mock import patch

import pandas as pd

import v5_consolidation_comparison as base


CONFIG = Path(__file__).with_name('configs') / 'v5_consolidation_comparison_v2.json'
BASE_SAFE_PAIR = base.safe_pair
# Separate material subtypes, rather than treating hypernyms as equivalences.
MATERIALS = {
    'wooden': 'wood', 'woody': 'wood', 'metallic': 'metal',
    'plastic': 'plastic', 'steel': 'steel', 'wood': 'wood', 'metal': 'metal',
    **{v: v for v in ('iron copper brass bronze gold silver aluminum aluminium '
                     'glass ceramic porcelain rubber leather cotton wool silk '
                     'stone concrete paper cardboard fabric polyester nylon '
                     'stainless titanium tin lead zinc bamboo').split()},
}
ATTRIBUTES = set(('small tiny big large long short tall high low wide narrow thin '
                  'thick round roundish circular oval rectangular square triangular '
                  'straight curved pointed sharp blunt red reddish blue bluish green '
                  'greenish yellow orange purple pink brown black white gray grey '
                  'transparent translucent opaque light heavy soft hard rough smooth '
                  'warm hot cold wet dry').split())
RELATIONS = {'in', 'on', 'under', 'above', 'below', 'inside', 'outside', 'between', 'without'}
TEMPORAL = {'laid', 'lays', 'laying', 'was', 'were', 'formerly', 'previously', 'currently'}


@lru_cache(maxsize=300000)
def safe_pair(left, right):
    if not BASE_SAFE_PAIR(left, right):
        return False
    def signature(text):
        words = set(re.findall(r"[a-z]+", text.lower()))
        return (frozenset(MATERIALS[w] for w in words if w in MATERIALS),
                frozenset(words & ATTRIBUTES), frozenset(words & RELATIONS),
                frozenset(words & TEMPORAL))
    return signature(left) == signature(right)


def reuse_nli(catalog, embeddings, output):
    """The stricter guard only removes candidates: reuse saved raw probabilities."""
    cfg = base.config()
    old = base.ROOT / cfg['reuse_nli_directory']
    source_manifest = json.loads((old.parent / 'source_hashes.json').read_text())
    if source_manifest[str(base.Path(base.__file__))] != base.io.sha(Path(base.__file__)):
        raise ValueError('Cached inference implementation changed')
    for name, digest in json.loads((old.parent / 'protocol.json').read_text()).items():
        if name.startswith('nli_') and name not in {'nli_directory'} and cfg.get(name) != digest:
            raise ValueError('Cached NLI settings differ')
    old_catalog = pd.read_csv(old.parent / 'feature_inventory.csv')
    if old_catalog.feature_id.tolist() != catalog.feature_id.tolist():
        raise ValueError('Cached NLI feature order differs')
    pairs = pd.read_csv(old / 'pair_scores.csv.gz')
    phrases = catalog.analysis_phrase.tolist()
    previous = pairs.guard_pass.copy()
    pairs['guard_pass'] = [safe_pair(phrases[i], phrases[j])
                          for i, j in pairs[['a', 'b']].itertuples(index=False, name=None)]
    if (pairs.guard_pass & ~previous).any():
        raise ValueError('Stricter guard unexpectedly requires uncached NLI')
    pairs['nli_accept'] = pairs.nli_accept & pairs.guard_pass
    pairs['verification_status'] = pairs.guard_pass.map({True: 'cached_local_nli', False: 'guard_rejected'})
    folder = output / 'nli'
    folder.mkdir(exist_ok=True)
    pairs.to_csv(folder / 'pair_scores.csv.gz', index=False)
    base.io.freeze(folder / 'cache_reuse.json', dict(
        source=str(old), pair_scores_sha256=base.io.sha(old / 'pair_scores.csv.gz'),
        source_protocol_sha256=base.io.sha(old / 'protocol.json'),
        new_inference_directions=0, guard_pass_pairs=int(pairs.guard_pass.sum())))
    return pairs


def run():
    cfg = json.loads(CONFIG.read_text())
    output = base.ROOT / cfg['output_directory']
    output.mkdir(parents=True, exist_ok=True)
    protected = [Path(__file__), CONFIG, base.ROOT / cfg['reuse_nli_directory'] / 'pair_scores.csv.gz']
    hashes = {str(p): base.io.sha(p) for p in protected}
    base.io.freeze(output / 'safety_extension_sources.json', hashes)
    with patch.object(base, 'CONFIG', CONFIG), patch.object(base, 'safe_pair', safe_pair), patch.object(base, 'nli_scores', reuse_nli):
        base.run()
    for path, digest in hashes.items():
        if base.io.sha(Path(path)) != digest:
            raise ValueError('Safety extension or cache changed')


if __name__ == '__main__':
    run()
