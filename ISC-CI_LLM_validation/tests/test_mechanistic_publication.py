import pytest


def test_publication_refuses_partial_study_before_git_or_network(tmp_path, monkeypatch):
    from semantic_retraining import mechanistic_study as study
    from semantic_retraining.mechanistic_publication import publish
    monkeypatch.setattr(study, 'OUTPUT', tmp_path)
    with pytest.raises(ValueError, match='completion'):
        publish(True)
