import pytest
from semantic_retraining.provisional import validate_config, PROVISIONAL_PROTOCOL


def copied_historical_config(name, tmp_path):
    import json
    from pathlib import Path

    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / name).read_text()
    )
    config["output_directory"] = str(tmp_path / "run")
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return path


def test_provisional_mode_is_explicit_and_fixed_budget_without_fake_review():
    config = {
        "protocol": PROVISIONAL_PROTOCOL,
        "allow_unreviewed": True,
        "seeds": [0, 1, 2, 3],
        "epochs": 30,
        "batch_size": 64,
        "learning_rate": 0.05,
        "max_seconds_per_model": 900,
        "archive_sha256": "a" * 64,
        "output_directory": "artifacts/semantic_retraining_provisional_fixture",
    }
    validate_config(config)
    with pytest.raises(ValueError, match="unreviewed"):
        validate_config({**config, "allow_unreviewed": False})
    with pytest.raises(ValueError, match="four"):
        validate_config({**config, "seeds": [0]})
    assert "reviews" not in config


def test_common_object_matching_does_not_guess_semantic_aliases():
    from semantic_retraining.provisional_comparison import crosswalk

    rows = crosswalk(
        ["fruit fly", "harp", "zeppelin", "recorder"],
        ["fruit_fly", "harp_", "Zeppelin", "flute2"],
    )
    assert [r["matched"] for r in rows] == [True, True, True, False]
    with pytest.raises(ValueError, match="Ambiguous"):
        crosswalk(["bee"], ["bee", "Bee"])
    rows = crosswalk(
        ["axe", "bowl"], ["axe", "bowl"], ["Tool", "Kitchen"], ["weapon", "weapon"]
    )
    assert not any(row["matched"] for row in rows)
    assert all(row["match_reason"] == "category_conflict" for row in rows)


def test_provisional_weights_are_not_accepted_as_reviewed_semantic_models(tmp_path):
    import pandas as pd
    from semantic_retraining.training_adapter import TaskDataset
    from semantic_retraining.train_isc import TrainingConfig
    from semantic_retraining.extract_representations import train_run, load_run

    dataset = TaskDataset(
        pd.DataFrame([[1, 0], [0, 1]], index=["a", "b"], columns=["x", "y"]),
        {"x": 0, "y": 1},
        2,
    )
    train_run(
        dataset,
        "fixture",
        0,
        TrainingConfig(max_epochs=1, stopping="fixed_budget"),
        tmp_path,
        "taxonomy",
        "unreviewed",
        protocol=PROVISIONAL_PROTOCOL,
    )
    with pytest.raises(ValueError, match="complete new semantic"):
        load_run(tmp_path)
    model, checkpoint, manifest = load_run(
        tmp_path, allowed_protocols={PROVISIONAL_PROTOCOL}
    )
    assert manifest["protocol"] == PROVISIONAL_PROTOCOL


def test_human_convergence_pilot_is_bounded_and_training_only(capsys, tmp_path):
    import json
    from pathlib import Path
    from semantic_retraining.provisional import main

    config = copied_historical_config(
        "provisional_isc_convergence_pilot.json", tmp_path
    )
    settings = validate_config(json.loads(config.read_text()))
    assert settings.learning_rate == 0.01 and settings.stopping == "convergence"
    assert settings.max_epochs == 1000 and settings.max_seconds == 900
    assert main(["--config", str(config), "--stage", "plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert (
        plan["models"] == 1 and plan["conditions"] == ["human"] and plan["seeds"] == [0]
    )
    with pytest.raises(SystemExit):
        main(["--config", str(config), "--stage", "compare", "--allow-unreviewed"])


def test_unreviewed_permission_cannot_be_implicit(tmp_path):
    from semantic_retraining.provisional import main

    with pytest.raises(SystemExit):
        main(
            [
                "--config",
                str(copied_historical_config("provisional_isc_fixed30.json", tmp_path)),
                "--stage",
                "train",
            ]
        )


def test_convergence_arm_is_matched_and_does_not_retrain_historical_controls(
    capsys, tmp_path
):
    import json
    from pathlib import Path
    from semantic_retraining.provisional import main

    config = copied_historical_config("provisional_isc_convergence.json", tmp_path)
    settings = validate_config(json.loads(config.read_text()))
    assert settings.stopping == "convergence" and settings.learning_rate == 0.01
    assert main(["--config", str(config), "--stage", "plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["models"] == 48 and len(plan["conditions"]) == 12
    assert not any(c.startswith("og_") for c in plan["conditions"])
