"""Conservative NOVA identity sensitivity: exact names are not verified senses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, pearsonr

from . import v6_followup as study

# A declared conservative lexical screen, not an exhaustive ontology or a relabeling.
POLYSEMOUS = {'plane', 'bat', 'mouse', 'tank', 'seal', 'crane', 'bass', 'date',
              'orange', 'bow', 'bowl', 'turkey', 'cricket', 'mole', 'trunk', 'kiwi'}


def identity_flags(mapping, objects):
    result = mapping.copy()
    result['potential_polysemy'] = result.source_name.map(study.normalized_name).isin(POLYSEMOUS)
    result['original_identity_unverified'] = ~objects.identity_reviewed.to_numpy(bool)
    result['include_primary'] = result.status.eq('exact') & ~result.potential_polysemy & ~result.original_identity_unverified
    result['reason'] = np.select([result.status.ne('exact'), result.original_identity_unverified, result.potential_polysemy],
        ['missing_or_ambiguous_name_match', 'original_identity_unverified', 'potential_polysemy_no_NOVA_sense_metadata'], default='exact_name_low_ambiguity_not_independently_sense_verified')
    return result


def run():
    directory = study.REPORT / 'experiment2_identity_sensitivity'
    if study.complete(directory): return
    matrices, objects, _, _ = study.inputs()
    nova_path = study.OUTPUT / 'external/nova/verified_matrix_cogsci2025.csv'
    nova = pd.read_csv(nova_path, index_col=0)
    mapping_path = study.REPORT / 'experiment2/nova_isc350_mapping.csv'
    mapping = identity_flags(pd.read_csv(mapping_path), objects)
    mapping.to_csv(directory / 'sense_ambiguity_mapping.csv', index=False)
    selected = mapping[mapping.include_primary]
    indices = selected.source_index.to_numpy(int); target = selected.target_index.to_numpy(int)
    from .original_isc import original_dataset
    human = original_dataset(study.prior.SOURCE, corrected=True).values[:, :2541]
    from v5_semantic_feasibility import inventory
    _, raw, _ = inventory()
    values = {'human': human[indices], 'v3_1_B': raw.iloc[indices].gt(0).to_numpy(float),
              **{c: m.iloc[indices].to_numpy(float) for c, m in matrices.items()},
              'nova': nova.iloc[target].to_numpy(float)}
    from .v6_followup_diagnostics import structural_metrics, argument_geometry, predictions
    rows = []; geometry = []
    distances = {}
    for condition, x in values.items():
        metrics, _ = structural_metrics(x, objects.iloc[indices].category)
        rows.append(dict(condition=condition, **metrics)); distances[condition] = pdist(x, 'cosine')
    for c, distance in distances.items():
        valid = np.isfinite(distance) & np.isfinite(distances['human'])
        geometry.append(dict(condition=c, matched_objects=len(indices),
            human_rdm_spearman=float(spearmanr(distance[valid], distances['human'][valid]).statistic),
            human_rdm_pearson=float(pearsonr(distance[valid], distances['human'][valid]).statistic)))
    pd.DataFrame(rows).to_csv(directory / 'strict_matched_structure.csv', index=False)
    pd.DataFrame(geometry).to_csv(directory / 'strict_matched_geometry.csv', index=False)
    source_examples = []
    for row in mapping[(mapping.status.eq('exact')) & ~mapping.include_primary].itertuples():
        features = nova.columns[nova.iloc[int(row.target_index)].eq(1)].tolist()
        source_examples.append(dict(original_name=row.source_name, original_category=row.category,
            reason=row.reason, example_nova_positive_descriptions=features[:60]))
    study.prior.io.freeze(directory / 'ambiguous_positive_profile_examples.json', source_examples)
    # Re-evaluate only the exact low-ambiguity intersection for human raw comparisons.
    old = pd.read_csv(study.REPORT / 'experiment2/raw_similarity_and_thematic_items.csv.gz')
    all_trials, source = predictions()
    item_source = all_trials[all_trials.condition.eq('released') & all_trials.seed.eq(0) & all_trials.task.isin(['similarity', 'thematic'])]
    allowed = set(selected.source_name.map(study.normalized_name))
    keep = []
    for row in item_source.to_dict('records'):
        columns = ['Premise 1', 'Conclusion'] if row['task'] == 'similarity' else [k for k in row if k.startswith('Argument ')]
        if all(study.normalized_name(row[k]) in allowed for k in columns if pd.notna(row[k])): keep.append(row['item_id'])
    subset = old[old.item_id.isin(keep)]
    subset.to_csv(directory / 'strict_raw_judgment_items.csv.gz', index=False)
    scores = []
    for (c, task, dataset), group in subset.groupby(['condition', 'task', 'dataset']):
        scores.append(dict(condition=c, task=task, dataset=dataset, items=len(group),
            pearson=float(pearsonr(group.prediction, group.human).statistic) if len(group) > 2 else np.nan,
            spearman=float(spearmanr(group.prediction, group.human).statistic) if len(group) > 2 else np.nan,
            directional_agreement=float((group.prediction.gt(0) == group.human.gt(.5)).mean()) if task == 'thematic' else np.nan))
    pd.DataFrame(scores).to_csv(directory / 'strict_raw_human_judgment_agreement.csv', index=False)
    record = dict(exact_name_matches=int(mapping.status.eq('exact').sum()), strict_primary_objects=len(selected),
        potentially_polysemous_exact_matches=int((mapping.status.eq('exact') & mapping.potential_polysemy).sum()),
        unverified_original_identity_exact_matches=int((mapping.status.eq('exact') & mapping.original_identity_unverified).sum()),
        method='Conservative metadata/declared-polysemy screen, not independent verified NOVA senses. No forced synonyms or row relabeling.',
        example='Original plane is a tool; NOVA plane includes aircraft-associated features such as AIRSHIP and TAKE TO AIRPORT. Identical strings do not certify the same intended object.',
        interpretation='Experiment2 original297-object outputs are NAME-MATCH sensitivity only. Prefer this stricter common-domain analysis, and retain residual uncertainty because NOVA provides no sense dictionary.')
    study.prior.io.freeze(directory / 'audit.json', record)
    (directory / 'RESULTS.md').write_text('# NOVA Identity Sensitivity\n\n' + json.dumps(record, indent=2) + '\n\n' +
        pd.DataFrame(geometry).to_markdown(index=False) + '\n\nNo previous report or scientific matrix overwritten; no training performed.\n')
    study.save_manifest(directory, [nova_path, mapping_path, source, Path(__file__)])


if __name__ == '__main__':
    run()
