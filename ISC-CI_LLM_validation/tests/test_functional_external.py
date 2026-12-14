import numpy as np


def test_argument_signature_is_order_invariant_but_preserves_conclusion_and_count():
    from semantic_retraining.functional_behavior import argument_signature
    assert argument_signature(['apple','pear'],'orange') == argument_signature(['pear','apple'],'orange')
    assert argument_signature(['apple'],'pear') != argument_signature(['apple','pear'],'pear')


def test_identity_mapping_only_uses_verified_aliases_not_automatic_singularization():
    from semantic_retraining.functional_behavior import identity_mapper
    f = identity_mapper(['apple','bass'], {'apples':'apple'})
    assert f('Apples') == 'apple'
    assert f('basses') is None and f('All fruits') is None


def test_independent_coverage_gate_does_not_treat_tiny_overlap_as_confirmation():
    from semantic_retraining.functional_behavior import coverage_gate
    assert not coverage_gate(19,20)['passed']
    assert not coverage_gate(30,100)['passed']
    assert coverage_gate(50,100)['passed']
    assert coverage_gate(0,0)['status'] == 'incompatible'


def test_previously_used_arguments_cannot_satisfy_independent_validation_gate():
    from semantic_retraining.functional_behavior import independence_gate
    r = independence_gate(658,1228,652)
    assert not r['passed'] and r['unused_eligible_items'] == 6


def test_original_workbook_sentinel_is_not_a_premise_or_an_alias_guess():
    from semantic_retraining.functional_behavior import workbook_argument, identity_mapper
    f=identity_mapper(['apple','pear'],{'apples':'apple'})
    p,q,reason=workbook_argument({'PREMISE CATEGORY 1':'apples','PREMISE CATEGORY 2':-99,
        'CONCLUSION CATEGORY':'pear','PROPERTY':-99},f)
    assert p==['apple'] and q=='pear' and not reason
    assert workbook_argument({'PREMISE CATEGORY 1':'apple','CONCLUSION CATEGORY':'all fruits','PROPERTY':-99},f)[2]
