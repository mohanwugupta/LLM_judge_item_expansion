import pytest

from semantic_retraining.unified_labels import auxiliary_payload, validate_auxiliary, combine_auxiliary


def unit():
    return {'key': 'object-batch', 'objects': [{'object_id': 'NOVA0001', 'original_nova_name': 'small bird',
        'source_features': [{'feature_id': 'N1', 'description': 'HAS WINGS'}]}]}


def record(size=0):
    return dict(object_id='NOVA0001', category_label=0, size_label=size,
        category_uncertain=False, size_uncertain=True, confidence=.6,
        inferred_meaning='A small bird.', anchor_ids=['ISC0001'], evidence_feature_ids=['p00'],
        explanation='Compared with original animal examples.')


def test_auxiliary_payload_uses_original_anchors_and_does_not_allow_null_training_labels():
    cfg = dict(model_id='offline', api_format='responses', supports_structured_outputs=True,
        max_output_tokens=4096, reasoning_effort='minimal')
    body = auxiliary_payload(unit(), [{'object_id': 'ISC0001', 'name': 'sparrow', 'size_label': 0, 'category_label': 0}], cfg)
    assert 'sparrow' in body['input'][1]['content']
    schema = body['text']['format']['schema']['properties']['labels']['items']['properties']
    assert schema['size_label']['type'] == 'integer'
    assert schema['category_label']['maximum'] == 2


def test_auxiliary_identity_and_evidence_are_checked_without_fabricating_labels():
    anchors = {'ISC0001'}
    assert validate_auxiliary({'labels': [record()]}, unit(), anchors)['NOVA0001']['size_label'] == 0
    for field, value in [('size_label', None), ('size_label', 2), ('category_label', 3),
                         ('object_id', 'other'), ('evidence_feature_ids', ['not_supplied'])]:
        wrong = record(); wrong[field] = value
        with pytest.raises(ValueError): validate_auxiliary({'labels': [wrong]}, unit(), anchors)


def test_auxiliary_disagreement_keeps_final_binary_label_and_uncertainty_provenance():
    a = record(0); b = record(1)
    out = combine_auxiliary(a, b)
    assert out['size_label'] == 1 and out['initial_size_label'] == 0
    assert out['size_uncertain'] and out['automated'] and not out['source_verified']
