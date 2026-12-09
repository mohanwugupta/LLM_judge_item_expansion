from pathlib import Path
import pytest
from semantic_retraining.unified_training import jobs, validate_fixed_settings


def test_training_queue_never_retrains_reused_models_and_respects_encoder_dependency():
    registry = dict(encoders=[dict(id='e0', reuse={'checkpoint': 'old'}), dict(id='e1', reuse=None)],
        contexts=[dict(id='c0', reuse={'checkpoint': 'old'}), dict(id='c1', reuse=None)])
    assert jobs(registry) == [('semantic', 'e1'), ('context', 'c1')]


def test_fixed_epochs_and_architecture_reject_silent_sweep():
    from semantic_retraining.unified_expansion import config
    cfg = config(); validate_fixed_settings(cfg)
    cfg['isc']['epochs'] = 70
    with pytest.raises(ValueError): validate_fixed_settings(cfg)
