from semantic_retraining.v6_followup_publication import archive_members


def test_publication_preserves_finals_but_not_weights_or_intermediate_states(tmp_path):
    for name in ['stage2/x/seed_0/checkpoint.pt', 'stage2/x/seed_0/epoch_0025/training_state.pt',
                 'external/qwen-small/model.safetensors', 'feature_first_collection/main_predictions.csv.gz']:
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'fixture')
    assert {str(p.relative_to(tmp_path)) for p in archive_members(tmp_path)} == {
        'stage2/x/seed_0/checkpoint.pt', 'feature_first_collection/main_predictions.csv.gz'}
