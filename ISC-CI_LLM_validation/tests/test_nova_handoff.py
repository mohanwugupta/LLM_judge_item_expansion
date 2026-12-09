from semantic_retraining.nova_handoff import readiness_status


def test_ready_status_removes_obsolete_unresolved_label_count(monkeypatch):
    from semantic_retraining import nova_handoff
    monkeypatch.setattr(nova_handoff, 'require_labels', lambda: {'nova': [1, 2]})
    result = readiness_status({'classification_complete': True, 'labels_pending': 6747, 'stage1_completed': 0})
    assert result['labels_pending'] == 0 and result['label_handoff_ready']
    assert result['stage1_completed'] == 0


def test_invalid_handoff_does_not_misreport_training_readiness(monkeypatch):
    from semantic_retraining import nova_handoff
    def invalid(): raise ValueError('Bad source labels')
    monkeypatch.setattr(nova_handoff, 'require_labels', invalid)
    result = readiness_status({'classification_complete': True, 'labels_pending': 6747})
    assert not result['label_handoff_ready']
    assert result['label_handoff_error'] == 'Bad source labels'
