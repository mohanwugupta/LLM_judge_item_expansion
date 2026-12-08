#!/usr/bin/env python3
"""Read-only independent checks and literal-original reference statistics."""
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import v5_consolidation_comparison as base
import v5_consolidation_comparison_v2 as revised


def verify_clusters(groups, phrases, embeddings, profiles, embedding_threshold, profile_threshold):
    checked = 0
    for group in groups:
        for i, j in itertools.combinations(group, 2):
            if not revised.safe_pair(phrases[i], phrases[j]):
                raise ValueError('Cluster safety violation')
            if embeddings[i] @ embeddings[j] < embedding_threshold - 1e-6:
                raise ValueError('Cluster embedding threshold violation')
            if profiles[i] @ profiles[j] < profile_threshold - 1e-6:
                raise ValueError('Cluster profile threshold violation')
            checked += 1
    return checked


def run():
    with patch.object(base, 'CONFIG', revised.CONFIG):
        cfg = base.config()
        source, report = base.locations()
        audit = report.parent / (report.name + '_audit_v1')
        audit.mkdir(exist_ok=True)
        manifest = json.loads((report / 'manifest.json').read_text())
        for path, digest in {**manifest['sources'], **manifest['files']}.items():
            if base.io.sha(Path(path)) != digest:
                raise ValueError('Completed comparison artifact changed: ' + path)
        catalog, e, profiles, long, objects, frequency, metadata = base.load_data()
        phrases = catalog.analysis_phrase.tolist()
        lookup = {f: i for i, f in enumerate(catalog.feature_id)}
        human = base.human_reference(objects, metadata)
        groups = json.loads((source / 'literal_original_proposals.json').read_text())['groups']
        assignments = base.original.make_assignments('B', phrases, groups, e, profiles, frequency)
        counts, _ = base.aggregate(long, assignments, objects)
        literal = base.matrix_metrics(counts, human, 'literal_original_audit_only')
        pd.DataFrame([literal]).to_csv(audit / 'literal_original_metrics.csv', index=False)
        violations = []
        for group in groups:
            for i, j in itertools.combinations(group, 2):
                if not revised.safe_pair(phrases[i], phrases[j]):
                    violations.append(dict(left=catalog.description.iloc[i], right=catalog.description.iloc[j],
                                           cosine=float(e[i] @ e[j]), profile=float(profiles[i] @ profiles[j])))
        pd.DataFrame(violations).to_csv(audit / 'literal_original_safety_violations.csv', index=False)
        checks = {}
        nli = pd.read_csv(source / 'nli/pair_scores.csv.gz')
        accepted = {(int(r.a), int(r.b)) for r in nli.itertuples() if r.nli_accept}
        for directory in sorted(source.iterdir()):
            if not directory.is_dir() or not (directory / 'assignments.csv').exists():
                continue
            assignments = pd.read_csv(directory / 'assignments.csv')
            clusters = [[lookup[f] for f in part.original_feature_id]
                        for _, part in assignments.groupby('cluster_id')]
            threshold = (int(directory.name.split('_')[1]) / 100 if directory.name.startswith('embedding_')
                         else .85 if directory.name.startswith('strict_profile')
                         else .8 if directory.name == 'bidirectional_nli' else 0.)
            profile = .5 if directory.name.startswith('strict_profile') else 0.
            checked = verify_clusters(clusters, phrases, e, profiles, threshold, profile)
            if directory.name == 'bidirectional_nli':
                for group in clusters:
                    for i, j in itertools.combinations(group, 2):
                        if (min(i, j), max(i, j)) not in accepted:
                            raise ValueError('NLI cluster includes an unverified pair')
            checks[directory.name] = dict(all_internal_pairs_checked=checked, safety_pass=True,
                                         embedding_floor=threshold, profile_floor=profile)
        # Original.normalize_phrase only lowercases and collapses whitespace. Verify
        # cached uncased MiniLM inputs are exactly the same tokens after that operation.
        from transformers import AutoTokenizer
        embedding_manifest = json.loads((base.ROOT / cfg['embedding_cache'] / 'embedding_manifest.json').read_text())
        # The downloaded MiniLM snapshot is discovered from the recorded configuration,
        # not replaced by another embedding model.
        revision = embedding_manifest['config']['revision']
        snapshot = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots' / revision
        if not snapshot.is_dir():
            raise ValueError('Original cached MiniLM tokenizer is unavailable')
        for name in ['tokenizer.json', 'tokenizer_config.json', 'vocab.txt']:
            if base.io.sha(snapshot / name) != embedding_manifest['config']['weights'][name]:
                raise ValueError('Original embedding tokenizer changed')
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        raw = tokenizer(catalog.description.tolist(), truncation=False)['input_ids']
        normalized = tokenizer(phrases, truncation=False)['input_ids']
        if raw != normalized:
            raise ValueError('Normalized phrase embeddings would require recomputation')
        base.io.freeze(audit / 'checks.json', dict(
            complete=True, original_matrix_unchanged=True, original_raw_mentions=len(long),
            literal_unsafe_internal_pairs=len(violations), condition_checks=checks,
            raw_normalized_token_parity_features=len(phrases), embedding_manifest=embedding_manifest,
            no_paid_calls=True, no_training=True))
        base.io.freeze(audit / 'manifest.json', dict(
            sources={str(Path(__file__)): base.io.sha(Path(__file__)),
                     str(report / 'manifest.json'): base.io.sha(report / 'manifest.json'),
                     str(revised.CONFIG): base.io.sha(revised.CONFIG),
                     str(Path(revised.__file__)): base.io.sha(Path(revised.__file__))},
            files={str(p): base.io.sha(p) for p in audit.iterdir() if p.is_file()}))
        print(json.dumps(dict(audit=str(audit), literal_metrics=literal, checked_conditions=checks), indent=2))


if __name__ == '__main__':
    run()
