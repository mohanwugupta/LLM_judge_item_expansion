import numpy as np
import pandas as pd
import pytest

from semantic_retraining.v6_followup import (
    exact_mapping, nested_completion, random_additions, crossed_jobs,
    heldout_split, stratified_feature_sample, grouped_feature_ids,
)


def test_mapping_never_infers_synonyms_or_resolves_duplicate_meanings():
    f = exact_mapping(['Apple', 'plane', 'bat', ' kiwi '], ['apple', 'airplane', 'bat', 'BAT', 'kiwi'])
    assert f.status.tolist() == ['exact', 'missing', 'ambiguous', 'exact']
    assert f.loc[0, 'target_index'] == 0
    assert pd.isna(f.loc[2, 'target_index'])


def test_nested_completion_exact_endpoints_counts_and_determinism():
    baseline = np.zeros((4, 8), bool); baseline[:, 0] = True
    added = np.zeros_like(baseline); added[:, 1:5] = True
    strata = np.array([[f'{i}_{j % 2}' for j in range(8)] for i in range(4)])
    a = nested_completion(baseline, added, strata, 12)
    b = nested_completion(baseline, added, strata, 12)
    assert np.array_equal(a[0.0], baseline)
    assert np.array_equal(a[1.0], baseline | added)
    previous = baseline
    for fraction, matrix in a.items():
        assert np.array_equal(matrix, b[fraction])
        assert (previous <= matrix).all()
        assert matrix.sum() == baseline.sum() + round(added.sum() * fraction)
        assert not (matrix & ~(baseline | added)).any()
        previous = matrix
    with pytest.raises(ValueError):
        nested_completion(baseline, baseline, strata, 12)


def test_null_totals_masks_and_independent_seeds():
    base = np.zeros((7, 12), bool); base[:, 0] = True
    pool = ~base; pool[:, 10:] = False
    additions = np.zeros_like(base); additions[:, 1:4] = True
    for mode in ['global', 'k10']:
        x = random_additions(base, additions, pool, mode, 1)
        y = random_additions(base, additions, pool, mode, 2)
        assert x.sum() == additions.sum() and not (x & base).any()
        if mode == 'k10': assert not (x & ~pool).any()
        assert not np.array_equal(x, y)
        assert np.array_equal(x, random_additions(base, additions, pool, mode, 1))


def test_null_sampling_handles_pandas_fortran_order_without_losing_assignments():
    base = np.asfortranarray(np.eye(5, 7, dtype=bool))
    additions = np.zeros_like(base); additions[:, 6] = True
    result = random_additions(base, additions, ~base, 'global', 1)
    assert result.sum() == 5
    assert not (result & base).any()


def test_cross_design_24_unique_models_without_unapproved_human_secondary():
    jobs = crossed_jobs()
    assert len(jobs) == 24
    assert len({(j['encoder'], j['context'], j['minimum'], j['seed']) for j in jobs}) == 24
    assert all(j['encoder'] != j['context'] for j in jobs)
    assert all(j['minimum'] == 4 for j in jobs if 'human' in [j['encoder'], j['context']])


def test_double_heldout_splits_exclude_uncertain_and_both_identity_leaks():
    cells = pd.DataFrame([dict(object_id=f'o{i}', feature_id=f'f{j}', state=state)
                          for i in range(40) for j in range(40) for state in [2, 3, 4, 0]])
    f = heldout_split(cells, 4)
    for split in ['train', 'development', 'test']:
        assert set(f.loc[f.split.eq(split), 'state']) <= {2, 3}
    for a, b in [('train', 'development'), ('train', 'test'), ('development', 'test')]:
        assert not set(f.loc[f.split.eq(a), 'object_id']) & set(f.loc[f.split.eq(b), 'object_id'])
        assert not set(f.loc[f.split.eq(a), 'feature_id']) & set(f.loc[f.split.eq(b), 'feature_id'])
    assert (f.loc[f.state.eq(4), 'split'] == 'uncertain').all()
    assert (f.loc[f.state.eq(0), 'split'] == 'excluded').all()


def test_stratified_pilot_known_probabilities_and_provisional_grouping():
    frame = pd.DataFrame(dict(feature_id=[f'f{i}' for i in range(60)],
                              stratum=[str(i % 6) for i in range(60)]))
    s = stratified_feature_sample(frame, 18, 123)
    assert len(s) == 18 and not s.feature_id.duplicated().any()
    assert s.inclusion_probability.eq(.3).all()
    assert len(s.stratum.unique()) == 6
    assert grouped_feature_ids(0) == 'taxonomic'
    assert grouped_feature_ids(24) == 'functional'
    assert grouped_feature_ids(32) == 'thematic_relational'
