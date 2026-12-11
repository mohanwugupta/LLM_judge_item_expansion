import pytest
from semantic_retraining.hybrid_improvements_analysis import novel_result_record


def test_existing_candidate_identifier_is_preserved_without_duplicate_keyword():
    original={'candidate':4,'Premise 1':'apple','Conclusion':'pear'}
    record=novel_result_record(original,4,condition='H1',native_margin=.2)
    assert record==dict(original,condition='H1',native_margin=.2)
    assert original=={'candidate':4,'Premise 1':'apple','Conclusion':'pear'}


def test_candidate_order_mismatch_is_not_silently_relabelled():
    with pytest.raises(ValueError,match='identifier'):novel_result_record({'candidate':7},4)
    assert novel_result_record({'Premise 1':'apple'},4)['candidate']==4
