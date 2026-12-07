from leuven_expansion import luna_dictionary_audit as audit
import pandas as pd
import pytest


def test_explicit_numeric_id_to_text_dictionary_only(tmp_path):
    path = tmp_path / "dictionary.csv"
    path.write_text("feature_id,feature_text\n0,has wings\n1,is green\n")
    result = audit.inspect_csv(path, slots=2541)
    assert result["explicit_id_text_rows"] == 2
    assert not result["complete_dictionary"]
    assert result["candidate_mapping"] == {"0": "has wings", "1": "is green"}
    path.write_text("feature_id,feature_text\n0,has wings\n0,is green\n")
    assert audit.inspect_csv(path, slots=2541)["conflicting_ids"] == ["0"]


def test_numeric_object_metadata_is_not_a_feature_dictionary(tmp_path):
    path = tmp_path / "objects.csv"
    path.write_text("name,category,size\nbee,insect,0\n")
    assert audit.inspect_csv(path, slots=2541)["explicit_id_text_rows"] == 0


def test_profile_matcher_aligns_object_names_and_recovers_shuffled_columns():
    reference = pd.DataFrame({'0': [1, 0, 1], '1': [0, 1, 1]}, index=['a','b','c'])
    raw = pd.DataFrame({'wings': [1, 1, 0], 'tail': [1, 0, 1]}, index=['c','a','b'])
    result = audit.match_applicability_columns(reference, raw)
    assert result['0']['candidate_ids'] == ['wings']
    assert result['1']['candidate_ids'] == ['tail']
    assert result['0']['status'] == 'unique_full_profile_candidate'
    assert not result['0']['historical_id_verified']


def test_profile_matcher_never_chooses_between_duplicate_patterns():
    reference = pd.DataFrame({'0': [1, 0], '1': [1, 0]}, index=['a','b'])
    raw = pd.DataFrame({'tail': [1, 0], 'fur': [1, 0]}, index=['a','b'])
    result = audit.match_applicability_columns(reference, raw)
    assert result['0']['candidate_ids'] == ['tail','fur']
    assert result['0']['status'] == result['1']['status'] == 'ambiguous'
    assert result['0']['matching_object_counts'] == [2,2]


def test_profile_matcher_exposes_partial_coverage_and_preserves_unknown_cells():
    reference = pd.DataFrame({'0': [1, 1, 0]}, index=['a','b','c'])
    raw = pd.DataFrame({'tail': [1, None]}, index=['a','c'])
    result = audit.match_applicability_columns(reference, raw)
    assert result['0']['candidate_ids'] == ['tail']
    assert result['0']['matching_object_counts'] == [1]
    assert result['0']['status'] == 'unique_partial_profile_candidate'
    assert not result['0']['historical_id_verified']


def test_profile_matcher_reports_unmatched_and_empty_observation_columns():
    reference = pd.DataFrame({'0': [1, 0]}, index=['a','b'])
    raw = pd.DataFrame({'none': [None,None], 'wrong': [0,1]}, index=['a','b'])
    result = audit.match_applicability_columns(reference, raw)
    assert result['0']['candidate_ids'] == [] and result['0']['status'] == 'unmatched'


def test_single_raw_candidate_cannot_uniquely_name_two_original_ids():
    reference = pd.DataFrame({'0': [1, 0], '1': [1,0]}, index=['a','b'])
    raw = pd.DataFrame({'tail': [1,0]}, index=['a','b'])
    result = audit.match_applicability_columns(reference, raw)
    assert result['0']['status'] == result['1']['status'] == 'ambiguous'


def test_all_zero_source_profile_does_not_identify_a_feature():
    reference = pd.DataFrame({'0': [0,0]}, index=['a','b'])
    raw = pd.DataFrame({'tail': [0,0]}, index=['a','b'])
    assert audit.match_applicability_columns(reference, raw)['0']['status'] == 'unmatched'


@pytest.mark.parametrize('case', ['nonbinary', 'duplicate_objects', 'no_overlap'])
def test_profile_matcher_refuses_invalid_alignment(case):
    reference = pd.DataFrame({'0': [1,0]}, index=['a','b'])
    raw = pd.DataFrame({'tail':[1,0]}, index=['a','b'])
    if case == 'nonbinary': raw.iloc[0,0] = 4
    if case == 'duplicate_objects': raw.index = ['a','a']
    if case == 'no_overlap': raw.index = ['x','y']
    with pytest.raises(ValueError): audit.match_applicability_columns(reference, raw)
