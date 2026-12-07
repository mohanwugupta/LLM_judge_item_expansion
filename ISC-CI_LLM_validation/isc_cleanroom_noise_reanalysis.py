"""Audit the actual cell29 noise recipe and reanalyse its newly generated table."""

import argparse
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/isc_cleanroom_20261122_v2"


def noise_recipe(source):
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

    def noise(name):
        matches = [
            k.value.value
            for n in calls
            if isinstance(n.func, ast.Name) and n.func.id == name
            for k in n.keywords
            if k.arg == "noise"
        ]
        if len(matches) != 1:
            raise ValueError("Ambiguous source noise recipe")
        return matches[0]

    repeats = [
        n.args[0].value
        for n in calls
        if isinstance(n.func, ast.Name) and n.func.id == "range"
    ]
    if len(repeats) != 1:
        raise ValueError("Ambiguous source repetition count")
    training = [
        n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "train"
    ]
    return dict(
        repeats=repeats[0],
        rt_noise=noise("calc_model_error"),
        choice_noise=noise("simulation_model"),
        training_calls=len(training),
    )


def redirect_saved_table(source, path):
    original = "'data/experiment3_simulation_data_0200.csv'"
    if source.count(original) != 1:
        raise ValueError("Expected exactly one original source table read")
    return source.replace(original, repr(str(path)))


def run():
    import pandas as pd
    import pingouin as pg
    from scipy.stats import ttest_rel
    from pandas.core.groupby.generic import DataFrameGroupBy

    old_mean = DataFrameGroupBy.mean

    def numeric_mean(self, *args, **kwargs):
        if not args:
            kwargs.setdefault("numeric_only", True)
        return old_mean(self, *args, **kwargs)

    DataFrameGroupBy.mean = numeric_mean
    source = OUTPUT / "cpu_replay/release"
    cells = json.loads((source / "Simulations.ipynb").read_text())["cells"]
    destination = OUTPUT / "noise_reanalysis"
    destination.mkdir(exist_ok=True)
    recipe = noise_recipe("".join(cells[29]["source"]))
    (destination / "source_recipe.json").write_text(json.dumps(recipe, indent=2))
    paths = {"archived": source / "data/experiment3_simulation_data_0200.csv"}
    paths.update(
        {
            case: OUTPUT / case / "cell_29_generated.csv"
            for case in ["literal", "cpu_replay"]
        }
    )
    rows = []
    for case, path in paths.items():
        if not path.exists():
            raise ValueError(f"Notebook generation not finished: {path}")
        folder = destination / case
        folder.mkdir(exist_ok=True)
        namespace = dict(pd=pd, pg=pg, ttest_rel=ttest_rel)
        tables = []
        namespace["display"] = lambda value: tables.append(value.copy())
        for index in [31, 32, 33]:
            original = "".join(cells[index]["source"])
            code = redirect_saved_table(original, path) if index == 31 else original
            capture = io.StringIO()
            start = len(tables)
            with redirect_stdout(capture):
                exec(
                    compile(
                        code,
                        str(source / "Simulations.ipynb") + f":cell{index}",
                        "exec",
                    ),
                    namespace,
                )
            (folder / f"cell{index}_stdout.txt").write_text(capture.getvalue())
            for j, table in enumerate(tables[start:]):
                table.to_csv(folder / f"cell{index}_table{j}.csv", index=False)
        frame = pd.read_csv(path)
        frame.groupby(["block_type", "size_condition", "cat_condition"])[
            ["rt", "error"]
        ].mean().to_csv(folder / "cell_means.csv")
        for dv in ["rt", "error"]:
            effects = (
                frame[frame.size_condition == "s_ms"]
                .groupby(["block_type", "model", "cat_condition"])[dv]
                .mean()
                .unstack()
            )
            benefit = effects["c_ma"] - effects["c_ms"]
            blocked = benefit.loc["blocked"]
            interleaved = benefit.loc["interleaved"]
            test = ttest_rel(blocked.values, interleaved.values)
            rows.append(
                dict(
                    case=case,
                    measure=dv,
                    blocked_effect=float(blocked.mean()),
                    interleaved_effect=float(interleaved.mean()),
                    difference=float((blocked - interleaved).mean()),
                    t=float(test.statistic),
                    p=float(test.pvalue),
                    repeats=int(frame.model.nunique()),
                    items=len(frame),
                    models_in_cell29_recipe=1,
                )
            )
    pd.DataFrame(rows).to_csv(destination / "contrast_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run()
