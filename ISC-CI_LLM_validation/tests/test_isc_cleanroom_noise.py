import json
from pathlib import Path

from isc_cleanroom_noise_reanalysis import noise_recipe, redirect_saved_table


def test_original_noise_recipe_is_present_and_is_repeated_evaluation_not_retraining():
    p = (
        Path(__file__).resolve().parents[1]
        / "upstream/IntegratedSemanticsControl/Simulations.ipynb"
    )
    cell = json.loads(p.read_text())["cells"][29]
    result = noise_recipe("".join(cell["source"]))
    assert result == dict(
        repeats=71, rt_noise=1.2, choice_noise=1.175, training_calls=0
    )


def test_new_simulation_reanalysis_changes_only_the_table_path():
    text = "model_data = pd.read_csv('data/experiment3_simulation_data_0200.csv')\nprint(model_data.rt.mean())"
    fixed = redirect_saved_table(text, "/tmp/new.csv")
    assert fixed == text.replace(
        "'data/experiment3_simulation_data_0200.csv'", "'/tmp/new.csv'"
    )
