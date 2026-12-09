from semantic_retraining.unified_collection_recovery import provider_payload


def test_provider_schema_repair_only_removes_unsupported_unique_items():
    body = {'input': ['same'], 'text': {'format': {'schema': {'type': 'array', 'uniqueItems': True,
        'items': {'type': 'string'}, 'maxItems': 4}}}}
    repaired = provider_payload(body)
    assert 'uniqueItems' not in repaired['text']['format']['schema']
    assert body['text']['format']['schema']['uniqueItems'] is True
    assert repaired['text']['format']['schema']['maxItems'] == 4
    assert repaired['input'] == body['input']
