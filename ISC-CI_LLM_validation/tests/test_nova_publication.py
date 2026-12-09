from pathlib import Path
from semantic_retraining.nova_publication import include_artifact


def test_cancelled_non_nova_weights_and_runtime_files_are_not_published():
    assert not include_artifact(Path('artifacts/nova_matched_20261208_v1/stage1/human/seed_0/epoch_040/model.pt'))
    assert not include_artifact(Path('artifacts/nova_only_20261208_v2/training.log'))
    assert not include_artifact(Path('artifacts/nova_only_comparisons_20261208_v2/receipts/response.json'))
    assert not include_artifact(Path('artifacts/nova_only_20261208_v2/accounting.sqlite3'))
    assert not include_artifact(Path('artifacts/nova_only_20261208_v2/.env'))


def test_nova_final_models_and_semantic_milestones_remain_reproducible():
    assert include_artifact(Path('artifacts/nova_only_20261208_v2/stage1/nova/seed_0/epoch_005/resume.pt'))
    assert include_artifact(Path('artifacts/nova_only_20261208_v2/stage1/nova/seed_0/epoch_040/model.pt'))
    assert include_artifact(Path('artifacts/nova_only_20261208_v2/stage2/nova_min4/seed_0/checkpoint.pt'))
    assert include_artifact(Path('artifacts/nova_only_20261208_v2/stage2/nova_min4/seed_0/epoch_0400/training_state.pt'))
    assert not include_artifact(Path('artifacts/nova_only_20261208_v2/stage2/nova_min4/seed_0/epoch_0025/training_state.pt'))


def test_preparation_inputs_and_prediction_arrays_are_included():
    assert include_artifact(Path('artifacts/nova_matched_20261208_v1/labels/final/nova.csv'))
    assert include_artifact(Path('artifacts/nova_matched_20261208_v1/stage1_matrices/nova.csv'))
    assert include_artifact(Path('artifacts/nova_only_comparisons_20261208_v2/representations/nova_min4_seed0.npz'))
