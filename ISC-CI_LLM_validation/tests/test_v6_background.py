from pathlib import Path
import pytest
from v6_background_collection import pipeline_commands


def test_background_uses_same_scoped_collector_then_offline_summary():
    collect,summary=pipeline_commands(Path('/tmp/.env'),16)
    assert collect[-4:]==['--workers','16','--env-file','/tmp/.env']
    assert '--live' in collect and '--stage' in collect
    assert collect[1].endswith('v6_completion_collection.py')
    assert summary[1].endswith('v6_completion_results.py')
    assert '--live' not in summary
    with pytest.raises(ValueError):pipeline_commands(Path('/tmp/.env'),17)
