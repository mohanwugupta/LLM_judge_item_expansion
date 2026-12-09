from pathlib import Path
import pytest
from semantic_retraining.unified_publication import include_artifact, partition


def test_publication_excludes_live_data_and_regenerable_caches():
    base = 'artifacts/unified_expanded_20261208_v1/'
    for suffix in ['accounting.sqlite3', '.env', 'collection/receipts/secret.json',
        'predictions/common/per_model/cache.csv', 'representation_cache/cache.npz',
        'stage2/a/seed_0/epoch_0100/training_state.pt', 'logs/run.log', 'pipeline_lock']:
        assert not include_artifact(Path(base+suffix))
    for suffix in ['task_labels/nova787.csv', 'objects/nova787_aux.csv',
        'stage1/nova787/seed_0/epoch_005/resume.pt', 'stage2/a/seed_0/checkpoint.pt',
        'stage2/a/seed_0/epoch_0400/training_state.pt', 'membership/a.csv.gz']:
        assert include_artifact(Path(base+suffix))


def test_previously_unpublished_reused_matched_seed_zero_is_included():
    assert include_artifact(Path('artifacts/nova_matched_20261208_v1/stage1/human/seed_0/epoch_040/model.pt'))
    assert not include_artifact(Path('artifacts/nova_matched_20261208_v1/stage1/v6_random/seed_0/epoch_040/model.pt'))


def test_archives_partition_by_byte_limit_without_dropping_files():
    assert partition([('a', 6), ('b', 4), ('c', 5)], 10) == [['a', 'b'], ['c']]
    with pytest.raises(ValueError): partition([('too_big', 11)], 10)
