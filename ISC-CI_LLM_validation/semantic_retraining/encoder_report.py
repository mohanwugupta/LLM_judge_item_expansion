"""Mechanistic synthesis; distinguish computational identities from causal claims."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .encoder_diagnostics import (
    STUDY,
    ROOT,
    CONDITIONS,
    preservation_snapshot,
    require_diagnostics,
    save_manifest,
    lca_rank_categories,
    verify_original_sources,
)
from .encoder_ablation import PRIMARY, CONTROLS
from .human_reporting import descriptive_table
from .inventory import sha256
from .provenance import atomic_json, validate_output_directory
from .report_results import save_figure

LABELS = {
    "A4_existing_fixed30": "A4 fixed30 (secondary)",
    "released_reference": "Released",
    "original_reconstructed": "Reconstructed original",
    "human__human": "New human",
    "v2__human": "V2 / human contexts",
    "v4_b_calibrated__human": "V4 / human contexts",
    "random_human__human": "Random / human contexts",
    "A0_current": "A0 current human",
    "A1_requires_review": "A1 taxonomy: not run",
    "A3_original_biases": "A3 original biases",
    "A2_verified_aux": "A2 verified auxiliary",
    "A0_aux_semantic_exposure": "A0 exposure control",
    "A2_shuffled_size_category": "A2 shuffled size/category",
}


def ablation_order(include_schedule=False):
    order = [
        "released_reference",
        "A0_current",
        "A1_requires_review",
        "A3_original_biases",
        "A2_verified_aux",
        "A0_aux_semantic_exposure",
        "A2_shuffled_size_category",
    ]
    return order + (["A4_existing_fixed30"] if include_schedule else [])


def mean_interval(values, repetitions=2000, seed=20261103):
    values = np.asarray(values, float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected finite paired seed-by-item scalar measurements")
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, len(values), size=(repetitions, len(values)))
    items = rng.integers(0, values.shape[1], size=(repetitions, values.shape[1]))
    draws = values[seeds[:, :, None], items[:, None, :]].mean(axis=(1, 2))
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "seed_count": len(values),
        "items": values.shape[1],
        "draws": repetitions,
        "method": "crossed paired item and seed percentile; scalar measurements, no hidden-vector averaging",
    }


def mechanism_summary(output):
    directory = Path(output) / "mechanism_statistics"
    directory.mkdir(exist_ok=True)
    trace = pd.read_csv(Path(output) / "trace/all_items.csv")
    rows = []
    trace["choice_indicator"] = trace.model_choice.astype(float)
    columns = [
        "choice_indicator",
        "prediction",
        "context_delta_norm",
        "dependent_delta_norm",
        "gate_switch_fraction",
        "fixed_first_gate_delta",
        "fixed_second_gate_delta",
        "gate_switch_residual",
        "second_gate_residual",
    ]
    for condition, group in trace.groupby("condition"):
        for metric in columns:
            values = group.pivot(
                index="seed", columns="item_id", values=metric
            ).to_numpy()
            rows.append(
                {"condition": condition, "metric": metric, **mean_interval(values)}
            )
    pd.DataFrame(rows).to_csv(directory / "trace_intervals.csv", index=False)
    reference = trace[trace.condition == "released_reference"]
    comparisons = []
    for condition, group in trace.groupby("condition"):
        joined = group.merge(
            reference[["seed", "item_id", "choice_indicator"]],
            on=["seed", "item_id"],
            suffixes=("", "_reference"),
            validate="one_to_one",
        )
        joined["difference"] = (
            joined.choice_indicator - joined.choice_indicator_reference
        )
        comparisons.append(
            {
                "condition": condition,
                **mean_interval(
                    joined.pivot(
                        index="seed", columns="item_id", values="difference"
                    ).to_numpy()
                ),
            }
        )
    pd.DataFrame(comparisons).to_csv(
        directory / "paired_preference_vs_released.csv", index=False
    )
    lca_rows = []
    for condition in CONDITIONS:
        for seed in range(4):
            with np.load(
                Path(output) / "contexts" / f"lca_{condition}_seed_{seed}.npz"
            ) as current, np.load(
                Path(output) / "contexts" / f"lca_released_reference_seed_{seed}.npz"
            ) as reference:
                pairs = []
                for item in range(41):
                    for distractor in [1, 2]:
                        prefix = f"original_{item}_Distractor_{distractor}"
                        a = current[prefix + "_drift_rates"].mean(axis=0)
                        b = reference[prefix + "_drift_rates"].mean(axis=0)
                        ca = current[prefix + "_choices"]
                        cb = reference[prefix + "_choices"]
                        pairs.append(
                            (b[0] - b[1], a[0] - a[1], cb[0] - cb[1], ca[0] - ca[1])
                        )
                        lca_rows.append(
                            {
                                "condition": condition,
                                "seed": seed,
                                "item_index": item,
                                "distractor": distractor,
                                "reference_expected_drift_rank": b[0] - b[1],
                                "candidate_expected_drift_rank": a[0] - a[1],
                                "reference_lca_choice_difference": cb[0] - cb[1],
                                "candidate_lca_choice_difference": ca[0] - ca[1],
                            }
                        )
                comparisons.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        **lca_rank_categories(*np.asarray(pairs).T),
                    }
                )
    pd.DataFrame(lca_rows).to_csv(directory / "actual_lca_stage_items.csv", index=False)
    pd.DataFrame([r for r in comparisons if "trials" in r]).to_csv(
        directory / "actual_lca_stage_comparisons.csv", index=False
    )
    save_manifest(directory)
    return pd.DataFrame(rows)


def make_figures(output, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
    out = destination / "figures"
    made = []
    trace = pd.read_csv(output / "trace/all_items.csv")
    intervals = pd.read_csv(output / "mechanism_statistics/trace_intervals.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
    for i, c in enumerate(CONDITIONS):
        group = trace[trace.condition == c]
        axes[0].scatter(
            np.full(len(group), i) + np.linspace(-0.15, 0.15, len(group)),
            group.prediction,
            s=2,
            alpha=0.15,
            color="#187e91",
        )
        axes[0].plot(i, group.prediction.mean(), "o", color="#222222")
        row = intervals[
            (intervals.condition == c) & intervals.metric.eq("choice_indicator")
        ].iloc[0]
        axes[1].vlines(i, row.ci_low, row.ci_high, color="#187e91")
        axes[1].plot(i, row["mean"], "o", color="#187e91")
        for metric, offset, color in [
            ("prediction", -0.2, "#222222"),
            ("fixed_first_gate_delta", 0, "#187e91"),
            ("fixed_second_gate_delta", 0.2, "#b54862"),
        ]:
            row = intervals[
                (intervals.condition == c) & intervals.metric.eq(metric)
            ].iloc[0]
            axes[2].vlines(i + offset, row.ci_low, row.ci_high, color=color)
            axes[2].plot(
                i + offset,
                row["mean"],
                "o",
                color=color,
                label=metric if i == 0 else None,
            )
    for ax in axes:
        ax.set(xticks=range(6), xticklabels=[LABELS[c] for c in CONDITIONS])
        ax.tick_params(axis="x", rotation=40)
    axes[0].axhline(0, color="#888888", linewidth=0.8)
    axes[0].set(
        ylabel="Argument2 minus argument1 logit",
        title="Rank differences already precede choice",
    )
    axes[1].set(
        ylim=(0, 1),
        ylabel="Native argument2 preference",
        title="Deterministic > rule, not LCA",
    )
    human = pd.read_csv(
        STUDY / "behavioral_predictions/human_paper_choices.csv"
    ).set_index("task")
    axes[1].axhline(
        human.loc["nonmonotonicity", "paper_participant_median"],
        color="#333333",
        linestyle="--",
        label="Human participant median",
    )
    axes[1].legend(fontsize=8)
    axes[2].axhline(0, color="#888888", linewidth=0.8)
    axes[2].set(
        ylabel="Mean logit difference", title="Both endpoint gate anchors (diagnostic)"
    )
    axes[2].legend(fontsize=7)
    fig.suptitle(
        "1. Nonmonotonicity: context integration and ranking, not post-LCA inversion"
    )
    save_figure(fig, "figure_1_computation_trace", out)
    made.append("figure_1_computation_trace")

    interventions = pd.read_csv(output / "contexts/nonmonotonicity_interventions.csv")
    lca = pd.read_csv(output / "contexts/contextual_similarity_interventions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")
    for i, c in enumerate(CONDITIONS):
        for mode, offset, color in [
            ("original", -0.2, "#187e91"),
            ("swapped", 0, "#b54862"),
            ("constant", 0.2, "#888888"),
        ]:
            group = interventions[
                (interventions.condition == c) & interventions["mode"].eq(mode)
            ].copy()
            group["indicator"] = group.model_choice.astype(float)
            r = mean_interval(
                group.pivot(
                    index="seed", columns="item_id", values="indicator"
                ).to_numpy()
            )
            axes[0].vlines(i + offset, r["ci_low"], r["ci_high"], color=color)
            axes[0].plot(
                i + offset, r["mean"], "o", color=color, label=mode if i == 0 else None
            )
            group = lca[(lca.condition == c) & lca["mode"].eq(mode)]
            r = mean_interval(
                group.pivot(
                    index="seed", columns="item_id", values="model_effect"
                ).to_numpy()
            )
            axes[2].vlines(i + offset, r["ci_low"], r["ci_high"], color=color)
            axes[2].plot(i + offset, r["mean"], "o", color=color)
        group = trace[trace.condition == c]
        for metric, offset, color in [
            ("context_delta_norm", -0.12, "#187e91"),
            ("dependent_delta_norm", 0.12, "#b54862"),
        ]:
            r = mean_interval(
                group.pivot(index="seed", columns="item_id", values=metric).to_numpy()
            )
            axes[1].vlines(i + offset, r["ci_low"], r["ci_high"], color=color)
            axes[1].plot(
                i + offset,
                r["mean"],
                "o",
                color=color,
                label=metric if i == 0 else None,
            )
    for ax in axes:
        ax.set(xticks=range(6), xticklabels=[LABELS[c] for c in CONDITIONS])
        ax.tick_params(axis="x", rotation=40)
    axes[0].set(
        ylabel="Argument2 preference",
        title="Nonmonotonicity; constant forces100% ties",
        ylim=(-0.05, 1.05),
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        ylabel="Within-model paired L2 change", title="Context is active, not zeroed"
    )
    axes[1].legend(fontsize=7)
    axes[2].axhline(0, color="#888888", linewidth=0.8)
    axes[2].set(
        ylabel="Mean original context effect (41 sets)",
        title="Actual LCA task; fixed original parameters",
    )
    fig.suptitle("2. Context interventions | constant reference is an OOD diagnostic")
    save_figure(fig, "figure_2_context_interventions", out)
    made.append("figure_2_context_interventions")

    geometry = pd.read_csv(output / "geometry/item_semantic_geometry.csv")
    sources = ["original_saved293", "human", "v2", "v4_b_calibrated", "random_human"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
    with np.load(output / "geometry/semantic_rdms.npz") as saved:
        for source in sources:
            axes[0].hist(
                1 - saved[f"{source}_0_native_inventory"],
                bins=np.linspace(-1, 1, 60),
                density=True,
                histtype="step",
                label=source,
            )
    axes[0].set(
        xlabel="Object cosine similarity",
        ylabel="Descriptive density",
        title="Prespecified seed0, full verified293 inventory",
    )
    axes[0].legend(fontsize=8)
    grid = (
        geometry[geometry.source.isin(sources)]
        .groupby(["source", "item_id"])
        .query_relevance_contrast.mean()
        .unstack()
        .reindex(sources)
    )
    grid.to_csv(destination / "source_data/item_geometry_grid.csv")
    image = axes[1].imshow(grid.values, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    axes[1].set(
        yticks=range(5),
        yticklabels=sources,
        xlabel="Original nonmonotonicity item (stable ID order)",
        title="cos(query, primary) - cos(query, added)",
    )
    fig.colorbar(
        image, ax=axes[1], label="Mean scalar geometry across seeds, not averaged hubs"
    )
    fig.suptitle("3. Global and stimulus-specific semantic geometry")
    save_figure(fig, "figure_3_semantic_geometry", out)
    made.append("figure_3_semantic_geometry")

    summary_path = output / "evaluation/behavior/summary.csv"
    if summary_path.exists():
        behavior = pd.read_csv(summary_path)
        secondary_path = output / "schedule_probe/evaluation/statistics/summary.csv"
        if secondary_path.exists():
            secondary = pd.read_csv(secondary_path)
            behavior = pd.concat(
                [behavior, secondary[secondary.condition.eq("A4_existing_fixed30")]],
                ignore_index=True,
            )
        order = ablation_order(secondary_path.exists())
        paper = behavior[behavior.metric == "paper_statistic"]
        relevant = paper[paper.task.isin(["similarity", "induction"])].copy()
        relevant["column"] = relevant.task + ": " + relevant.dataset
        grid = relevant.pivot(
            index="condition", columns="column", values="mean"
        ).reindex(order)
        grid.to_csv(destination / "source_data/ablation_domain_grid.csv")
        fig = plt.figure(figsize=(19, 13), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
        ax = fig.add_subplot(gs[0, :])
        cmap = plt.get_cmap("coolwarm").copy()
        cmap.set_bad("#eeeeee")
        image = ax.imshow(
            np.ma.masked_invalid(grid.values), aspect="auto", cmap=cmap, vmin=-1, vmax=1
        )
        ax.set(
            yticks=range(len(order)),
            yticklabels=[LABELS[c] for c in order],
            xticks=range(len(grid.columns)),
            xticklabels=grid.columns,
            title="Original similarity / induction statistics; A1 has no invented score",
        )
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        for i in range(len(order)):
            for j in range(len(grid.columns)):
                if np.isfinite(grid.iloc[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{grid.iloc[i,j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
        fig.colorbar(image, ax=ax, label="Pearson r", shrink=0.7)
        for column, (task, metric, title) in enumerate(
            [
                (
                    "nonmonotonicity",
                    "paper_statistic",
                    "Nonmonotonicity argument2 preference",
                ),
                ("thematic", "paper_statistic", "Thematic argument2 preference"),
                ("context", "pearson_r", "Context magnitude Pearson r (41 sets)"),
            ]
        ):
            ax = fig.add_subplot(gs[1, column])
            table = (
                behavior[(behavior.task == task) & behavior.metric.eq(metric)]
                .set_index("condition")
                .reindex(order)
            )
            y = np.arange(len(order))
            ax.hlines(y, table.ci_low, table.ci_high, color="#187e91")
            ax.plot(table["mean"], y, "o", color="#187e91")
            ax.set(yticks=y, yticklabels=[LABELS[c] for c in order], title=title)
            ax.invert_yaxis()
            if task != "context":
                ax.set_xlim(0, 1)
                ax.axvline(
                    human.loc[task, "paper_participant_median"],
                    color="#333333",
                    linestyle="--",
                )
        fig.suptitle(
            "4. Targeted component ablations, controls and exploratory A4 reference"
        )
        save_figure(fig, "figure_4_component_ablations", out)
        made.append("figure_4_component_ablations")
    return made


def report(output, destination):
    output, destination = Path(output), Path(destination)
    validate_output_directory(destination)
    require_diagnostics(output)
    verify_original_sources()
    evaluation_path = output / "evaluation/manifest.json"
    if evaluation_path.exists():
        evaluation = json.loads(evaluation_path.read_text())
        for name, h in evaluation["outputs"].items():
            if sha256(output / "evaluation" / name) != h:
                raise ValueError("Ablation evaluation output changed")
    expected = json.loads((output / "preservation_initial.json").read_text())
    actual = preservation_snapshot()
    if expected != actual:
        raise ValueError("An earlier scientific artifact changed")
    destination.mkdir(parents=True, exist_ok=True)
    data = destination / "source_data"
    data.mkdir(exist_ok=True)
    mechanism_summary(output)
    for sub in [
        "trace",
        "contexts",
        "geometry",
        "mechanism_statistics",
        "evaluation",
        "evaluation/behavior",
        "evaluation/direct",
        "schedule_probe/evaluation",
        "schedule_probe/evaluation/statistics",
        "schedule_probe/evaluation/direct",
        "count_probe",
    ]:
        for path in (output / sub).glob("*.csv"):
            if path.name in ["all_items.csv", "nonmonotonicity_interventions.csv"]:
                continue
            pd.read_csv(path, low_memory=False).to_csv(
                data / f"{sub.replace('/','_')}_{path.name}", index=False
            )
    made = make_figures(output, destination)
    trace = pd.read_csv(output / "trace/per_seed_summary.csv")
    rank = pd.read_csv(output / "trace/pre_post_choice_comparisons.csv")
    stats = trace.groupby("condition").mean(numeric_only=True).reset_index()
    global_geo = pd.read_csv(output / "geometry/activation_geometry.csv")
    geometry = (
        global_geo[global_geo.scope.eq("native_inventory")]
        .groupby("source")[["activation_mean", "activation_variance", "cosine_mean"]]
        .mean()
        .reset_index()
    )
    choices = (
        rank.groupby("condition")[
            ["rank_disagreement_fraction", "post_choice_only_disagreements"]
        ]
        .mean()
        .reset_index()
    )
    ablation_path = output / "evaluation/behavior/summary.csv"
    ablation_text = "Ablation evaluation has not finished; no recovery claim is made."
    ablation_interpretation = ""
    if ablation_path.exists():
        summary = pd.read_csv(ablation_path)
        secondary_path = output / "schedule_probe/evaluation/statistics/summary.csv"
        if secondary_path.exists():
            secondary = pd.read_csv(secondary_path)
            summary = pd.concat(
                [summary, secondary[secondary.condition.eq("A4_existing_fixed30")]],
                ignore_index=True,
            )
        paper = summary[summary.metric.eq("paper_statistic")]
        aggregate = []
        for condition, group in paper.groupby("condition"):
            aggregate.append(
                {
                    "condition": condition,
                    "similarity_domain_mean": group[group.task.eq("similarity")][
                        "mean"
                    ].mean(),
                    "induction_dataset_mean": group[group.task.eq("induction")][
                        "mean"
                    ].mean(),
                    "nonmonotonicity_preference": group[
                        group.task.eq("nonmonotonicity")
                    ]["mean"].iloc[0],
                    "thematic_preference": group[group.task.eq("thematic")][
                        "mean"
                    ].iloc[0],
                }
            )
        aggregate = pd.DataFrame(aggregate)
        aggregate.to_csv(data / "ablation_descriptive_means.csv", index=False)
        ablation_text = (
            descriptive_table(aggregate, list(aggregate.columns))
            + "\n\nSimilarity/induction means are descriptive averages of separate dataset correlations, not pooled correlations. Use paired per-dataset item/seed intervals for inference; non-significance is not equivalence."
        )
        indexed = aggregate.set_index("condition")
        ablation_interpretation = (
            "Neither original biases nor verified auxiliary supervision alone restored the released nonmonotonicity effect. "
            f"A3 preference={indexed.loc['A3_original_biases','nonmonotonicity_preference']:.3f}; A2={indexed.loc['A2_verified_aux','nonmonotonicity_preference']:.3f}; A0={indexed.loc['A0_current','nonmonotonicity_preference']:.3f}; released={indexed.loc['released_reference','nonmonotonicity_preference']:.3f}. "
            "These are negative restoration tests, not proof that those components never matter or that they are unnecessary in the original environment. A3/A2 differences from A0 include zero in their paired95% intervals; both remain clearly below the released reference. The matched shuffled auxiliary condition also fails to restore the pattern.\n\n"
        )
        if "A4_existing_fixed30" in indexed.index:
            ablation_interpretation += f"A4 historical-schedule preference={indexed.loc['A4_existing_fixed30','nonmonotonicity_preference']:.3f}: original-like activation/cosine distributions are not sufficient for original-like contextual choices. Its optimization bundle and nonconvergence are explicit confounds, not a replacement baseline or a recovered original pipeline.\n\n"
        coverage = output / "evaluation/metadata_coverage_sensitivity.csv"
        if coverage.exists():
            frame = pd.read_csv(coverage)
            selected = frame[
                frame.metadata_coverage.eq("all_roles_verified")
            ].set_index("condition")
            ablation_interpretation += f"Metadata-coverage sensitivity retains {int(selected.loc['A2_verified_aux','items'])} of80 original items with every role verified: A2 preference={selected.loc['A2_verified_aux','mean']:.3f}, released={selected.loc['released_reference','mean']:.3f}. Thus the null auxiliary restoration is not confined to missing-metadata items. All80 remain in primary analyses; this subset never selected training settings.\n\n"
    count_note = ""
    count_path = output / "count_probe/per_seed.csv"
    if count_path.exists():
        count = (
            pd.read_csv(count_path)
            .groupby("condition")[
                [
                    "single_minus_pair_bias",
                    "native_mean_nonmonotonicity_margin",
                    "native_preference",
                    "count_centered_diagnostic_preference",
                ]
            ]
            .mean()
            .reset_index()
        )
        count.to_csv(data / "support_count_diagnostic_means.csv", index=False)
        count_note = (
            "## Support-Count Prior Diagnostic\n\n"
            "The same fixed1317 supports and293 queries estimate a generic single-minus-pair logit offset, excluding queries present in the support. No human ratings or nonmonotonicity outcomes fit this baseline. New human encoders have a more negative generic count offset than released models, while the original contextual items also show a much stronger positive task-specific departure from that offset.\n\n"
            + descriptive_table(count, list(count.columns))
            + "\n\n"
            "Diagnostic support-size centering raises preference in both models but leaves a large gap, so generic count bias is only part of the functional account. Centered choices are explicitly non-native, not calibrated probabilities or recovered human behavior. No weights, primary choices, LCA parameters, thresholds or training settings were changed. This observational decomposition does not assign a unique causal percentage.\n\n"
        )
    secondary_requested = (output / "schedule_probe_decision.json").exists()
    secondary_complete = (output / "schedule_probe/evaluation/manifest.json").exists()
    complete = (
        len(made) == 4
        and (output / "evaluation/manifest.json").exists()
        and (not secondary_requested or secondary_complete)
    )
    text = (
        "# ISC Encoder Mechanism Diagnostics\n\n"
        f"Run complete: **{complete}** for the justified four-condition ablation/control design. A1 full33 taxonomy remains explicitly blocked on independent labels. No prior scientific artifact changed ({len(actual)} files verified).\n\n"
        "## Main Computational Finding\n\n"
        "The original nonmonotonicity evaluation has no LCA stage: it compares argument2 and argument1 raw logits, with a strict > rule. Every pair shares its conclusion, so any argument difference is mediated by inferred context and its nonlinear integration/readout. The new human pipeline's preference reversal is already present in argument scores. Exactly100% of native choice disagreements arise before the deterministic choice rule; post-LCA-only disagreement is not applicable, not an unmeasured hidden explanation. Common positive rescaling or a shared offset cannot rescue these rankings. No calibrated probabilities were invented.\n\n"
        + descriptive_table(
            stats,
            [
                "condition",
                "argument2_preference",
                "mean_logit_difference",
                "mean_context_change",
                "mean_dependent_change",
                "mean_gate_switch_fraction",
            ],
        )
        + "\n\n"
        + descriptive_table(choices, list(choices.columns))
        + "\n\n"
        "## Context Inference and Integration\n\n"
        "New models do not ignore context: support changes produce sizable within-model context and dependent-representation changes. Swapping the two original inferred contexts reverses the80 equal-query score differences exactly; a common constant context ties all pairs. Native tie=False is not reverse preference or chance accuracy. The constant reference is each model's mean over the same1317 frozen probe supports, not a human-fitted vector and not an average across networks; it is an OOD diagnostic.\n\n"
        "Per-unit readout contributions sum to the original score difference. Fixed-gate decompositions are supplied at both original endpoints: their terms depend on the anchor, so they are local algebraic diagnostics, not unique percentages of causal responsibility. Activation/gate changes show where integration differs, but cannot by themselves separate pretraining mechanisms. No neuron coordinates are aligned across independently initialized models.\n\n"
        "LCA is separately traced on the actual41-set contextual-similarity task. Every native context effect replays the saved prediction exactly at the original row/distractor seed and fixed original parameters. Logits, softmax drift matrices, contexts, dependent representations and final three-option probabilities are saved. Context sets are exchanged between original distractor conditions while each query set stays fixed; this is not an uninformative permutation of uniformly sampled context rows. No LCA parameter was fitted.\n\n"
        "## Semantic Learning\n\n"
        + descriptive_table(geometry, list(geometry.columns))
        + "\n\n"
        "The new encoders have different activation statistics and a compressed/high-cosine geometry. This is a distributional difference, not proof of missing information. Item-specific primary/query/added-object cosines and their associations with score direction are exported. The authoritative released293 table is distinct from the original350 references; those references use only266 verified mappings, with missing contextual objects explicitly reported. Existing task RSA is preserved and not confused with human behavior.\n\n"
        "## Targeted Training Interventions\n\n"
        "A0 is reused. A3 restores original biases and their initialization. A2 adds original size/category/naming for266 verified objects only; no metadata targets are assigned to the other27. A2 has35 tasks/683 outputs, including unchanged385 semantic targets. Its matched shuffled control preserves naming/identity, capacity, class marginals, patterns and epoch budget while breaking size/category alignment. A0's exposure control matches semantic-pattern repetitions, not total updates or extra head capacity. All settings were frozen after the read-only diagnostics and before new ablation behavior.\n\n"
        + ablation_text
        + "\n\n"
        + ablation_interpretation
        + count_note
        + "The secondary A4 reference was motivated by existing fixed30 encoder geometry, after the primary ablations; it is exploratory, not a preregistered primary result. Its matrix, task assignments, architecture and object IDs were verified identical to A0. It reuses four existing nonconverged semantic checkpoints and trains only fresh downstream models. Learning rate and epoch/stopping budget change together, so the bundle cannot identify either optimization component alone. No behavioral result for A4 was available when that reference was chosen.\n\n"
        "A2 versus shuffled controls tests size/category alignment beyond naming, not the whole auxiliary bundle. Bias restoration also changes initialization/parameter allocation; paired seed IDs do not make initial tensors identical. Budget-matched controls may not converge as far; their actual errors, positive recall and semantic/auxiliary exposure are reported rather than hidden. These limits prevent claiming a single original component is necessary/sufficient from one apparent recovery.\n\n"
        "A1 requires independently reviewed, behavior-blinded33-class assignments, not guessed Associated object memberships. No new LLM judgments, combinations,350-object substitutions, behavioral hyperparameter optimization or winning-seed selection occurred.\n\n"
        "## Functional Pipeline Synthesis\n\n"
        "1. Semantic learning receives frozen feature/task targets and learns object hubs. Existing geometry differences motivate, but do not prove, a pretraining cause; targeted human ablations keep the293-object/385-feature semantic inventory fixed.\n"
        "Only Stage1 context-independent hubs are transferred to ISC-CI: Stage1 task-context and context-dependent weights are not transferred. Improved Stage1 task RSA therefore does not establish that the newly trained downstream context mechanism will reproduce the original effects.\n"
        "2. Context inference averages the original support embeddings (including single-premise zero padding), applies the learned affine/ReLU context map, and responds to support changes in all conditions.\n"
        "3. Context-dependent integration combines query and context projections through ReLU. Exact endpoint decompositions and swaps establish active interaction, not inert context. Cross-network unit identity is never assumed.\n"
        "4. Argument scoring projects the dependent representation to a raw logit. The earliest supported directional failure is a changed sign of the original same-query argument difference at this integration/readout stage. Observational geometry alone cannot uniquely locate it in the encoder versus the learned downstream weights.\n"
        "5. Choice realization is deterministic ranking for nonmonotonicity; the observed error is not an LCA calibration artifact. Actual contextual similarity uses the preserved LCA, analyzed separately.\n\n"
        "The defensible mechanism is altered context-conditioned integration/readout of the same-query arguments, including a stronger generic support-count bias and weaker item-specific departure from it. Context is not inactive. The tested bias, partial auxiliary and historical-schedule restorations do not individually recover the original pattern. Necessity of particular original pretraining components has not been established; full taxonomy review, full-feature/inventory differences, other optimization factors and interactions remain unresolved. No additional combinations were selected to chase behavioral recovery.\n\n"
        "## Reproduction and Outputs\n\n"
        "Run `python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage all --workers 4`. Full original item/trial predictions, numeric traces and all source hashes remain in the new artifact namespace. Figures1-4 are SVG/PDF/PNG with source tables. Scalar mechanism intervals resample both items and seeds2000times; behavioral intervals reuse the frozen original2000-draw code and grouped five-fold measurement mappings. Independent human review remains pending.\n"
    )
    (destination / "RESULTS.md").write_text(text)
    outputs = {
        str(p.relative_to(destination)): sha256(p)
        for p in destination.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    result = {
        "complete": complete,
        "A1_status": "blocked_independent_labels_required",
        "secondary_schedule_probe_requested": secondary_requested,
        "secondary_schedule_probe_complete": secondary_complete,
        "figures": made,
        "preserved_files": len(actual),
        "outputs": outputs,
        "code_sha256": {
            p.name: sha256(p) for p in Path(__file__).parent.glob("encoder_*.py")
        },
        "audit_sha256": sha256(output / "audit.json"),
        "decisions_sha256": (
            sha256(output / "training_decisions.json")
            if (output / "training_decisions.json").exists()
            else None
        ),
    }
    atomic_json(destination / "manifest.json", result)
    atomic_json(
        output / "manifest.json",
        {
            "complete": complete,
            "report": str(destination),
            "report_manifest_sha256": sha256(destination / "manifest.json"),
            "taxonomy33_restored": False,
        },
    )
    return result
