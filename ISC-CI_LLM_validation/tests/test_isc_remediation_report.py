import pandas as pd
import pytest

from semantic_retraining.isc_remediation_report import triplet_statistics, validate_jobs


def test_triplet_summary_keeps_mapping_variants_separate_and_excludes_ensemble():
    rows = [
        dict(group=g, seed=s, variant=v, item=i, correct=int(g == "released"))
        for g in ["released", "fresh"]
        for s in [-1, 0, 1]
        for v in [0, 1]
        for i in range(3)
    ]
    result = triplet_statistics(pd.DataFrame(rows))
    assert len(result) == 4
    assert set(result.variant) == {0, 1}
    assert set(result.seed_count) == {2}
    assert set(result["items"]) == {3}
    assert (result[result.group == "fresh"]["mean"] == 0).all()
    assert (result[result.group == "released"].ci_low == 1).all()


def test_incomplete_repaired_job_cannot_support_practical_review():
    with pytest.raises(ValueError, match="Incomplete"):
        validate_jobs([])


def test_scoped_review_is_explicit_and_checked_before_training(monkeypatch):
    import run_semantic_retraining
    from semantic_retraining import isc_remediation_report, native_isc

    calls = []
    monkeypatch.setattr(
        isc_remediation_report,
        "require_practical_review",
        lambda: calls.append("review"),
    )
    monkeypatch.setattr(native_isc, "main", lambda argv: calls.append(argv))
    run_semantic_retraining.main(
        [
            "--profile",
            "archived-native",
            "--accept-documented-isc-limitations",
            "--stage",
            "train",
        ]
    )
    assert calls == ["review", ["--stage", "train"]]


def test_scoped_review_missing_fails_closed(tmp_path):
    from semantic_retraining.isc_remediation_report import require_practical_review

    with pytest.raises((FileNotFoundError, ValueError)):
        require_practical_review(tmp_path)


def test_crosswalk_identity_collisions_are_reported_not_silently_selected():
    from semantic_retraining.isc_remediation_report import mapping_integrity

    variants = {
        "0": {"indices": {"a": 0, "b": 1, "c": 0}},
        "1": {"indices": {"a": 0, "b": 1, "c": 2}},
    }
    trials = pd.DataFrame([dict(head="a", O1="b", O2="c")])
    audit = mapping_integrity(variants, trials)
    assert audit[0]["colliding_names"] == [["a", "c"]]
    assert audit[0]["collapsed_trials"] == 1
    assert audit[1]["one_to_one"] is True
    assert audit[1]["collapsed_trials"] == 0
