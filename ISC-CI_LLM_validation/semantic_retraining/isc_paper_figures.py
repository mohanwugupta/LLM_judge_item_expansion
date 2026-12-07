"""Figures from saved original-ISC replication results; no model fitting."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .isc_paper import OUTPUT, SOURCE, source_modules


def figures():
    destination = OUTPUT / "figures"
    destination.mkdir(exist_ok=True)
    records = json.loads((OUTPUT / "experiment_summary.json").read_text())
    frame = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "outputs"} for r in records]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = {"released": "#267b68", "fresh": "#ad4d66"}
    for ax, condition in zip(axes, ["blocked", "interleaved"]):
        for group in ["released", "fresh"]:
            curves = []
            for seed in range(10):
                curves.append(
                    pd.read_csv(
                        OUTPUT
                        / "experiments"
                        / condition
                        / group
                        / f"seed_{seed}/learning_curve.csv"
                    )
                )
            for feature, style in [("within", "-"), ("across", "--")]:
                y = np.stack([c[c.color == feature].y.to_numpy() for c in curves])
                x = np.arange(y.shape[1])
                ax.plot(
                    x,
                    y.mean(0),
                    style,
                    color=colors[group],
                    label=f"{group}: {feature}",
                )
        ax.set(
            title=condition.capitalize(),
            xlabel="Native metric index (not epoch)",
            ylabel="Cosine distance",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8)
    fig.suptitle("Analysis 5: Literal Released Training Code")
    fig.savefig(destination / "control_learning.png", dpi=180)
    plt.close(fig)

    triplets = pd.read_csv(OUTPUT / "triplet_saved_predictions.csv")
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    x = np.arange(len(triplets))
    ax.bar(
        x - 0.19,
        triplets.human_majority_agreement,
        0.38,
        color="#267b68",
        label="Human majority agreement",
    )
    ax.bar(
        x + 0.19,
        triplets.saved_model_agreement,
        0.38,
        color="#ad4d66",
        label="Saved model predictions",
    )
    ax.set(
        xticks=x,
        xticklabels=triplets.group,
        ylim=(0, 1.05),
        ylabel="Agreement",
        title="Experiment 1: Released CSV (Not Regenerated Predictions)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    fig.savefig(destination / "triplet_saved_results.png", dpi=180)
    plt.close(fig)

    _, data, _ = source_modules()
    from contextlib import chdir

    with chdir(SOURCE):
        human = data.load_behavioral_data()
    human = human[human.participant_type != "random"].copy()
    human["rt"] = np.log(human.rt)
    model = pd.read_csv(SOURCE / "data/experiment3_simulation_data_0200.csv")
    model = model[model.block_type != "random"].copy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    labels = ["s_ma / c_ma", "s_ma / c_ms", "s_ms / c_ma", "s_ms / c_ms"]
    for row, block in enumerate(["blocked", "interleaved"]):
        for col, (name, values, subject, block_column) in enumerate(
            [
                ("Model (released noisy CSV)", model, "model", "block_type"),
                (
                    "Human (log RT, correct trials)",
                    human[human.correct == 1],
                    "participant",
                    "block_type_agg",
                ),
            ]
        ):
            selected = values[values[block_column] == block]
            cells = (
                selected.groupby([subject, "size_condition", "cat_condition"])
                .rt.mean()
                .reset_index()
            )
            cells["centered"] = cells.rt - cells.groupby(subject).rt.transform("mean")
            mean = cells.groupby(["size_condition", "cat_condition"]).centered.mean()
            axes[row, col].bar(
                np.arange(4),
                [mean.loc[s, c] for s in ["s_ma", "s_ms"] for c in ["c_ma", "c_ms"]],
                color=["#267b68", "#ad4d66"] * 2,
            )
            axes[row, col].set(
                xticks=np.arange(4),
                xticklabels=labels,
                ylabel="Subject-centered response",
                title=f"{block}: {name}",
            )
            axes[row, col].tick_params(axis="x", labelsize=8)
            axes[row, col].spines[["top", "right"]].set_visible(False)
            axes[row, col].axhline(0, color="#555555", linewidth=0.7)
    fig.suptitle("Experiment 3: Source-Data Reanalysis (Means Only)")
    fig.savefig(destination / "experiment3_source_data.png", dpi=180)
    plt.close(fig)
    return destination


if __name__ == "__main__":
    figures()
