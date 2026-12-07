from types import SimpleNamespace
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

import audit_stage1_dictionary_matching as audit


def fixture_archive(tmp_path, monkeypatch, *, names=('a', 'c'), votes=(2, 3), extra=False):
    rows = [
        ['', 'feature/ exemplar ENGLISH', '', *names],
        ['feature/ exemplar DUTCH', '', 'freq', *names],
        ['heeft vleugels', 'has wings', 10, *votes],
    ]
    if extra:
        rows.append(['heeft vleugels', 'has wings', 10, 4, 4])
    sheet = SimpleNamespace(name='sum', nrows=len(rows), ncols=len(rows[0]),
                            cell_value=lambda i,j: rows[i][j])
    book = SimpleNamespace(sheets=lambda: [*[SimpleNamespace(name=f'participant {i}') for i in range(1,5)], sheet],
                           sheet_by_name=lambda name: sheet)
    monkeypatch.setitem(sys.modules, 'xlrd', SimpleNamespace(open_workbook=lambda **kw: book))
    monkeypatch.setattr(audit, 'CATEGORIES', {'Birds': 'bird'})
    path = tmp_path/'source.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('exceldata/TypeI_ExemplarFeatureMatrices/exemplarBirdsDiagonalMatrices.xls', b'fixture')
    metadata = pd.DataFrame(dict(name=['a','b'], category=['bird','bird']))
    return path, metadata


def test_missing_object_is_not_zero_and_sum_sheet_is_not_a_fifth_rater(tmp_path, monkeypatch):
    path, meta = fixture_archive(tmp_path, monkeypatch)
    matrix, catalog, coverage = audit.load_leuven_profiles(path, meta)
    key = next(iter(catalog))
    assert matrix.loc['a',key] == 0  # 2/4 is not a strict majority.
    assert np.isnan(matrix.loc['b',key])
    assert coverage['exact_named_object_matches'] == 1
    assert coverage['unmatched_original_objects'] == ['b']


def test_any_vote_is_an_explicit_forensic_hypothesis(tmp_path, monkeypatch):
    path, meta = fixture_archive(tmp_path, monkeypatch)
    matrix, catalog, coverage = audit.load_leuven_profiles(path, meta, minimum_votes=1)
    assert matrix.loc['a',next(iter(catalog))] == 1
    assert coverage['binary_rule'].startswith('forensic hypothesis')


def test_duplicate_source_object_names_are_not_merged(tmp_path, monkeypatch):
    path, meta = fixture_archive(tmp_path, monkeypatch, names=('a','a'))
    matrix, _, coverage = audit.load_leuven_profiles(path, meta)
    assert matrix.isna().all().all() and coverage['exact_named_object_matches'] == 0


def test_conflicting_repeat_feature_cells_remain_unknown(tmp_path, monkeypatch):
    path, meta = fixture_archive(tmp_path, monkeypatch, extra=True)
    matrix, _, coverage = audit.load_leuven_profiles(path, meta)
    assert matrix.isna().all().all()
    assert coverage['conflicting_duplicate_cells'] == 1


def test_fractional_rater_counts_are_not_silently_binarized(tmp_path, monkeypatch):
    path, meta = fixture_archive(tmp_path, monkeypatch, votes=(3.5, 3))
    matrix, _, _ = audit.load_leuven_profiles(path, meta)
    assert matrix.isna().all().all()
