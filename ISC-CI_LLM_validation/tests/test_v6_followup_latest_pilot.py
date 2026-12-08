import json
from semantic_retraining.v6_followup_finalize import latest_pilot_paths


def test_final_report_uses_completed_recovery_not_stale_partial_snapshot(tmp_path):
    artifact = tmp_path/'artifacts'; report = tmp_path/'reports'; root = tmp_path/'root'
    old, old_report = latest_pilot_paths(artifact, report, root)
    assert old == artifact/'feature_first_collection/status.json'
    recovered = artifact/'feature_first_retry_20261208_v2/status.json'
    recovered.parent.mkdir(parents=True); recovered.write_text(json.dumps(dict(complete=True)))
    assert latest_pilot_paths(artifact, report, root)[0] == old
    new_report = root/'reports/v6_followup_feature_first_retry_20261208_v2/experiment7_collected'
    new_report.mkdir(parents=True); (new_report/'manifest.json').write_text(json.dumps(dict(complete=True)))
    assert latest_pilot_paths(artifact, report, root) == (recovered, new_report)
