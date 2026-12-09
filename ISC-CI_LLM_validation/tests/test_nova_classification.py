import pandas as pd
import pytest
from semantic_retraining.nova_classification import classification_payload, validate_final_labels


def test_payload_reuses_existing_classifier_without_model_calls():
    settings = dict(model_id='offline', max_output_tokens=2048, api_format='responses',
                    supports_structured_outputs=True, reasoning_effort='minimal')
    unit = dict(features=[dict(feature_id='N1', description='NOT always edible')])
    body = classification_payload(unit, settings)
    assert body['model'] == 'offline'
    assert 'NOT always edible' in body['input'][1]['content']
    assert body['text']['format']['schema']['properties']['labels']['minItems'] == 1
    assert body['text']['format']['schema']['properties']['labels']['items']['properties']['task_id']['maximum'] == 32


def test_handoff_refuses_missing_wrong_text_or_new_task_ids_and_preserves_flags():
    catalog = pd.DataFrame(dict(feature_id=['N1'], description=['may be edible']))
    rows = pd.DataFrame(dict(feature_id=['N1'], description=['may be edible'], task_id=[24],
                             uncertain=[True], out_of_inventory=[True], automated=[True], human_validated=[False]))
    assert validate_final_labels(catalog, rows).uncertain.all()
    for column, value in [('description', 'is edible'), ('task_id', 33), ('uncertain', False)]:
        bad = rows.copy(); bad[column] = value
        with pytest.raises(ValueError): validate_final_labels(catalog, bad)
