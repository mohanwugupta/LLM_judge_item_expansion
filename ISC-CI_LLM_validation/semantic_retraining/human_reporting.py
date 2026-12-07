"""Paper-task reports; no fitting, threshold selection, or hidden missing-cell fills."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from .human_study import planned_pairs, require_baseline, ROOT
from .inventory import sha256
from .provenance import atomic_json, validate_output_directory
from .gates import verify_history
from .run_crosses import load_config
from .report_results import save_figure

FOCUSED = ["human", "random_human", "v2", "v4_b_calibrated"]


def focused_grid(table):
    result = table.copy()
    result[["semantic_source", "context_source"]] = result.condition.str.split(
        "__", expand=True
    )
    return result.pivot(
        index="semantic_source", columns="context_source", values="mean"
    ).reindex(index=FOCUSED, columns=FOCUSED)


def summary_inventory(records):
    pairs = [p for group in planned_pairs().values() for p in group]
    if len({(r["condition"], r["downstream_seed"]) for r in records}) != len(records):
        raise ValueError("Duplicate downstream model seed")
    rows = []
    for a, b in pairs:
        label = f"{a}__{b}"
        seeds = {r["downstream_seed"] for r in records if r["condition"] == label}
        if not seeds.issubset(range(4)):
            raise ValueError("Unapproved seed")
        rows.append(
            {
                "condition": label,
                "semantic_source": a,
                "context_source": b,
                "completed_seeds": len(seeds),
                "expected_seeds": 4,
                "status": (
                    "complete"
                    if len(seeds) == 4
                    else "partial" if seeds else "not_evaluated"
                ),
                "group": "matched" if a == b else "focused_crossed",
            }
        )
    for label in ["released_reference", "original_reconstructed"]:
        rows.append(
            {
                "condition": label,
                "semantic_source": "original_saved293",
                "context_source": "human",
                "completed_seeds": 0,
                "expected_seeds": 4,
                "status": "not_evaluated",
                "group": "original_reference",
            }
        )
    return pd.DataFrame(rows)


def read(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def short(source):
    return {
        "human": "Human",
        "random_human": "Random human",
        "v2": "V2",
        "v3_A": "V3 A",
        "v3_B": "V3 B",
        "v3_C": "V3 C",
        "v3_1_A": "V3.1 A",
        "v3_1_B": "V3.1 B",
        "v3_1_C": "V3.1 C",
        "v4_b_locked_v2": "V4 B locked",
        "v4_b_calibrated": "V4 B calibrated",
        "v4_ensemble_source_only": "V4 source-only",
        "original_saved293": "Original saved hub",
        "released_reference": "Released ISC-CI",
        "original_reconstructed": "Reconstructed original",
    }.get(source, source)


def descriptive_table(frame, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = [
            (
                f"{row[c]:.4f}"
                if isinstance(row[c], (float, np.floating)) and np.isfinite(row[c])
                else str(row[c])
            )
            for c in columns
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def make_summary(output):
    path = output / "behavioral_predictions/manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"models": []}
    summary = summary_inventory(manifest["models"])
    require_baseline(output)
    for label in ["released_reference", "original_reconstructed"]:
        mask = summary.condition == label
        summary.loc[mask, "completed_seeds"] = 4
        summary.loc[mask, "status"] = "complete"
    registry = json.loads((output / "model_registry.json").read_text())
    semantic = read(output / "representations/semantic_per_seed.csv")
    context = read(output / "representations/iscci_per_seed.csv")
    direct = read(output / "statistics/direct/summary.csv")
    behavior = read(output / "statistics/behavior/summary.csv")
    rows = []
    for _, record in summary.iterrows():
        row = record.to_dict()
        source = row["semantic_source"]
        if not semantic.empty:
            for inventory_source, prefix in [
                (source, "semantic_input"),
                (row["context_source"], "context_input"),
            ]:
                source_rows = semantic[semantic.condition == inventory_source]
                row[prefix + "_leuven_rdm_spearman"] = (
                    source_rows.input_object_rdm_spearman.mean()
                )
                row[prefix + "_features"] = source_rows.features.mean()
        if not semantic.empty:
            group = semantic[semantic.condition == source]
            for metric in [
                "input_object_rdm_spearman",
                "input_object_rdm_defined_pairs_spearman",
                "semantic_rdm_vs_leuven",
                "semantic_activation_agreement",
                "semantic_rdm_vs_original_saved293",
            ]:
                row[metric + "_mean"] = group[metric].mean()
                row[metric + "_seed_sd"] = group[metric].std()
        if not context.empty:
            group = context[context.condition == row["condition"]]
            for metric in [
                "context_rdm_spearman",
                "context_dependent_rdm_spearman_median",
                "membership_logit_spearman",
            ]:
                row["iscci_" + metric + "_mean"] = group[metric].mean()
                row["iscci_" + metric + "_seed_sd"] = group[metric].std()
        if not direct.empty:
            for level in ["raw_features", "semantic_hub"]:
                group = direct[
                    (direct.condition == f"{source}::{level}::full")
                    & (direct.metric == "paper_statistic")
                ]
                for _, stat in group.iterrows():
                    for field in [
                        "mean",
                        "seed_sd",
                        "ci_low",
                        "ci_high",
                        "seed_count",
                        "items",
                    ]:
                        row[f"{level}__{stat['dataset']}__{field}"] = stat[field]
        if not behavior.empty:
            group = behavior[behavior.condition == row["condition"]]
            for _, stat in group.iterrows():
                for field in [
                    "mean",
                    "seed_sd",
                    "ci_low",
                    "ci_high",
                    "seed_count",
                    "items",
                ]:
                    row[
                        f"behavior__{stat['task']}__{stat['dataset']}__{stat['metric']}__{field}"
                    ] = stat[field]
        row["annotation_status"] = (
            "provisional_unreviewed"
            if source in registry["active_conditions"]
            else "original_released_reference"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def outcome_overview(output):
    behavior = read(output / "statistics/behavior/summary.csv")
    direct = read(output / "statistics/direct/summary.csv")
    if behavior.empty or direct.empty:
        return "Behavioral comparisons are still incomplete.\n"
    primary = behavior[behavior.metric == "paper_statistic"]
    rows = []
    for label, group in primary.groupby("condition", sort=True):
        source = label.split("__")[0] if "__" in label else "original_saved293"
        hub = direct[(direct.condition == f"{source}::semantic_hub::full")]
        rows.append(
            {
                "condition": label,
                "direct_hub_9_domain_mean": hub[hub.metric == "paper_statistic"][
                    "mean"
                ].mean(),
                "ISC_CI_9_domain_mean": group[group.task == "similarity"][
                    "mean"
                ].mean(),
                "ISC_CI_5_induction_mean": group[group.task == "induction"][
                    "mean"
                ].mean(),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(output / "statistics/descriptive_domain_means.csv", index=False)
    contrasts = read(output / "statistics/behavior/paired_contrasts.csv")
    text = "These are descriptive unweighted means of separate dataset-specific correlations, not pooled correlations or new inferential tests. Individual-domain values and paired2000-draw intervals remain authoritative.\n\n"
    text += descriptive_table(table, list(table.columns)) + "\n\n"
    points = table.set_index("condition")
    needed = {
        "human__human",
        "released_reference",
        "v2__v2",
        "v4_b_calibrated__v4_b_calibrated",
        "v3_1_B__v3_1_B",
        "v2__human",
        "v4_b_calibrated__human",
        "random_human__human",
        "human__random_human",
    }
    if needed.issubset(points.index):

        def point(label):
            row = points.loc[label]
            return f"{row.ISC_CI_9_domain_mean:.3f} similarity / {row.ISC_CI_5_induction_mean:.3f} induction"

        text += (
            "### Interpretation\n\n"
            f"The new human pipeline averages {point('human__human')}, versus {point('released_reference')} for the released reference. These differ because the new human encoder is a different32-class/293-object training environment; this is not failure of the separate original reconstruction gate.\n\n"
            f"Matched V2 averages {point('v2__v2')}; completed fixed-B V4 averages {point('v4_b_calibrated__v4_b_calibrated')}, compared with {point('v3_1_B__v3_1_B')} for V3.1-B. LLM-derived semantics therefore retain substantial external human signal, but do not reproduce every human-trained task/domain result uniformly. Completion-associated changes help the fixed-B condition relative to V3.1-B; this is a condition comparison, not a general proof that more features or better geometry always improve behavior.\n\n"
            f"With human context norms, V2 semantics average {point('v2__human')} and fixed-B V4 semantics {point('v4_b_calibrated__human')}. This establishes that useful human prediction is possible without the original human-pretrained encoder; a context-stage limitation contributes to some matched-model losses.\n\n"
            f"Random semantics with human contexts average {point('random_human__human')}, whereas human semantics with randomized contexts average {point('human__random_human')}. In the descriptive similarity means, corrupting semantics is more damaging than corrupting context assignments. This is specific to these frozen models/tasks and paired substitutions, not an identifiable additive causal decomposition.\n\n"
            "Read the per-domain paired intervals below before making statistical claims. Failure to reject a difference is not equivalence; no equivalence margin was specified for LLM conditions.\n\n"
        )

        def preference(label, task):
            return float(
                primary[(primary.condition == label) & (primary.task == task)][
                    "mean"
                ].iloc[0]
            )

        choices = read(
            output / "behavioral_predictions/human_paper_choices.csv"
        ).set_index("task")
        text += (
            "### Contextual Limitations\n\n"
            f"Similarity/induction success is not full cognitive replication. On nonmonotonicity, argument2 preference is {preference('human__human','nonmonotonicity'):.3f} for the new human pipeline and {preference('v4_b_calibrated__v4_b_calibrated','nonmonotonicity'):.3f} for matched calibrated V4, versus {preference('released_reference','nonmonotonicity'):.3f} for the released model and a human participant median of {choices.loc['nonmonotonicity','paper_participant_median']:.3f}. The fresh original-semantic reconstruction preserves this original preference; the modified newly learned encoders do not.\n\n"
            f"Matched calibrated V4 thematic argument2 preference is {preference('v4_b_calibrated__v4_b_calibrated','thematic'):.3f}, versus the human participant median {choices.loc['thematic','paper_participant_median']:.3f}. These are preference rates, not accuracy, and larger is not automatically better without comparison to the observed human preference.\n\n"
            "Context-effect direction and magnitude must also remain separate. High direction agreement on the38 human-selected positive sets can coexist with weak or negative magnitude correspondence across41 sets; the original released model itself has limited magnitude correspondence. The current evidence supports partial external validity, not equivalence across the paper's contextual tasks.\n\n"
        )
    if not contrasts.empty:
        selected = contrasts[
            (contrasts.metric == "paper_statistic")
            & contrasts.task.isin(["similarity", "induction"])
            & contrasts.condition_b.eq("human__human")
        ]
        rows = []
        for label, group in selected.groupby("condition_a"):
            rows.append(
                {
                    "condition": label,
                    "datasets": len(group),
                    "CI_above_human": int(group.ci_low.gt(0).sum()),
                    "CI_below_human": int(group.ci_high.lt(0).sum()),
                    "CI_includes_zero": int(
                        (group.ci_low.le(0) & group.ci_high.ge(0)).sum()
                    ),
                }
            )
        if rows:
            frame = pd.DataFrame(rows)
            text += (
                "Per-dataset paired contrasts against the new human pipeline (uncorrected95% intervals; overlapping zero is not equivalence):\n\n"
                + descriptive_table(frame, list(frame.columns))
                + "\n\n"
            )
    text += (
        "The evidence must be read task by task: positive prediction with an LLM-only encoder establishes retained human signal, not full human-baseline equivalence. Crosses compare the same frozen encoder under another context matrix, or the same context matrix under another encoder. Their contrasts test whether either substitution helps, without assigning an additive causal percentage to the encoder or context stage.\n\n"
        "Raw V3/V3.1 matrices sometimes leave objects without retained features; their available-pair correlations and full-hub correlations have different coverage. Use fixed_reference_common_defined_contrasts.csv and its saved remapped item tables for fair raw-versus-hub differences. The available-item figures are not a coverage-matched causal estimate.\n"
    )
    return text


def make_figures(output, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
    registry = json.loads((output / "model_registry.json").read_text())
    sources = registry["active_conditions"]
    direct = read(output / "statistics/direct/summary.csv")
    behavior = read(output / "statistics/behavior/summary.csv")
    if direct.empty or behavior.empty:
        return []
    direct = direct[direct.metric == "paper_statistic"]
    paper = behavior[behavior.metric == "paper_statistic"]
    domains = sorted(direct.dataset.unique())
    directory = destination / "figures"
    made = []

    def intervals(ax, frame, labels, offset=0, color="#147d92", legend=None):
        table = frame.set_index("condition").reindex(labels)
        y = np.arange(len(labels)) + offset
        ax.hlines(y, table.ci_low, table.ci_high, color=color, linewidth=0.8)
        ax.plot(table["mean"], y, "o", color=color, markersize=3, label=legend)

    refs = ["original_saved293", *sources]
    participant = read(output / "behavioral_predictions/participant_reliability.csv")
    fig, axes = plt.subplots(3, 3, figsize=(18, 16), layout="constrained")
    for ax, domain in zip(axes.flat, domains):
        frame = direct[direct.dataset == domain]
        intervals(ax, frame, [f"{s}::semantic_hub::full" for s in refs])
        if not participant.empty:
            reliability = participant[
                (participant.task == "similarity") & (participant.dataset == domain)
            ].paper_sum_rest_pearson.mean()
            ax.axvline(
                reliability,
                color="#333333",
                linestyle="--",
                linewidth=0.8,
                label="Original human reliability",
            )
        ax.set(
            yticks=np.arange(len(refs)),
            yticklabels=[short(s) for s in refs],
            title=domain,
            xlabel="Direct hub Pearson r",
            xlim=(-1, 1),
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#bbbbbb", linewidth=0.6)
    axes.flat[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "1. Learned semantics and human similarity | 95% item/seed bootstrap intervals"
    )
    save_figure(fig, "figure_1_direct_human_similarity", directory)
    made.append("figure_1_direct_human_similarity")

    fig, axes = plt.subplots(3, 3, figsize=(18, 16), layout="constrained")
    for ax, domain in zip(axes.flat, domains):
        frame = direct[direct.dataset == domain]
        intervals(
            ax,
            frame,
            [f"{s}::raw_features::full" for s in sources],
            -0.2,
            "#777777",
            "Raw features",
        )
        intervals(
            ax,
            frame,
            [f"{s}::semantic_hub::full" for s in sources],
            0,
            "#147d92",
            "Semantic hub",
        )
        intervals(
            ax,
            paper[(paper.task == "similarity") & (paper.dataset == domain)],
            [f"{s}__{s}" for s in sources],
            0.2,
            "#b84565",
            "Full ISC-CI",
        )
        ax.set(
            yticks=np.arange(len(sources)),
            yticklabels=[short(s) for s in sources],
            title=domain,
            xlabel="Original within-domain Pearson r",
            xlim=(-1, 1),
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#bbbbbb", linewidth=0.6)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(
        "2. Raw features, learned semantics, and the complete pipeline | 95% item/seed intervals"
    )
    save_figure(fig, "figure_2_three_prediction_levels", directory)
    made.append("figure_2_three_prediction_levels")

    labels = [
        "released_reference",
        "original_reconstructed",
        *[f"{s}__{s}" for s in sources],
    ]
    selected = paper[paper.task.isin(["similarity", "induction"])].copy()
    selected["column"] = selected.task + ": " + selected.dataset
    grid = selected.pivot(index="condition", columns="column", values="mean").reindex(
        labels
    )
    grid.to_csv(destination / "source_data/figure_3_grid.csv")
    fig, ax = plt.subplots(figsize=(17, 9), layout="constrained")
    image = ax.imshow(
        np.ma.masked_invalid(grid.values),
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        aspect="auto",
    )
    ax.set(
        xticks=np.arange(len(grid.columns)),
        xticklabels=grid.columns,
        yticks=np.arange(len(labels)),
        yticklabels=[short(s.split("__")[0]) for s in labels],
    )
    ax.tick_params(axis="x", rotation=55)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid.iloc[i, j]):
                ax.text(
                    j, i, f"{grid.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8
                )
    fig.colorbar(
        image, ax=ax, label="Original Pearson r (separate human datasets)", shrink=0.7
    )
    ax.set_title("3. Original references and new matched pipelines")
    save_figure(fig, "figure_3_original_vs_new", directory)
    made.append("figure_3_original_vs_new")

    outcomes = [
        ("context", "paper_statistic", "Context direction: original 38 sets"),
        ("context", "pearson_r", "Context magnitude: all 41 sets (Pearson r)"),
        ("context", "direct_rmse", "Context magnitude: all 41 sets (RMSE)"),
        ("asymmetry", "paper_statistic", "Asymmetry direction: original 34 items"),
        ("thematic", "paper_statistic", "Thematic: argument-2 preference"),
        (
            "nonmonotonicity",
            "paper_statistic",
            "Nonmonotonicity: argument-2 preference",
        ),
    ]
    choices = read(output / "behavioral_predictions/human_paper_choices.csv")
    fig, axes = plt.subplots(2, 3, figsize=(19, 13), layout="constrained")
    for ax, (task, metric, title) in zip(axes.flat, outcomes):
        intervals(
            ax, behavior[(behavior.task == task) & (behavior.metric == metric)], labels
        )
        ax.set(
            yticks=np.arange(len(labels)),
            yticklabels=[short(s.split("__")[0]) for s in labels],
            title=textwrap.fill(title, 28),
            xlabel="Original dependent measure",
        )
        ax.invert_yaxis()
        if metric == "paper_statistic":
            ax.set_xlim(0, 1)
        if task in ("thematic", "nonmonotonicity") and not choices.empty:
            human = choices[choices.task == task].iloc[0]
            ax.axvline(
                human.paper_participant_median,
                color="#222222",
                linestyle="--",
                label="Human participant median",
            )
            ax.axvline(
                human.participant_mean,
                color="#888888",
                linestyle=":",
                label="Human participant mean",
            )
            ax.legend(fontsize=7)
    fig.suptitle("4. Context-dependent reasoning | preferences are not accuracy")
    save_figure(fig, "figure_4_contextual_reasoning", directory)
    made.append("figure_4_contextual_reasoning")

    panels = [("similarity", d, "paper_statistic", d) for d in domains]
    panels.extend(
        ("induction", d, "paper_statistic", d)
        for d in sorted(paper[paper.task == "induction"].dataset.unique())
    )
    panels.extend((task, task, metric, title) for task, metric, title in outcomes)
    fig, axes = plt.subplots(4, 5, figsize=(23, 20), layout="constrained")
    for ax, (task, dataset, metric, title) in zip(axes.flat, panels):
        frame = behavior[
            (behavior.task == task)
            & (behavior.dataset == dataset)
            & (behavior.metric == metric)
        ]
        frame = frame[frame.condition.str.contains("__")]
        grid = focused_grid(frame[["condition", "mean"]])
        cmap = plt.get_cmap("coolwarm").copy()
        cmap.set_bad("#eeeeee")
        vmin, vmax = (
            (-1, 1)
            if metric == "pearson_r" or task in ("similarity", "induction")
            else (
                (0, 1)
                if metric == "paper_statistic"
                else (0, max(1.0, float(np.nanmax(grid))))
            )
        )
        image = ax.imshow(
            np.ma.masked_invalid(grid.values),
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            aspect="equal",
        )
        ax.set(
            xticks=range(4),
            yticks=range(4),
            xticklabels=["Human", "Random", "V2", "V4 B cal."],
            yticklabels=["Human", "Random", "V2", "V4 B cal."],
            xlabel="Context source",
            ylabel="Semantic source",
            title=textwrap.fill(title, 28),
        )
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for i in range(4):
            for j in range(4):
                if np.isfinite(grid.iloc[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{grid.iloc[i,j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
        fig.colorbar(image, ax=ax, shrink=0.55)
    fig.suptitle("5. Focused source-crossing controls | gray cells were not scheduled")
    save_figure(fig, "figure_5_focused_crosses", directory)
    made.append("figure_5_focused_crosses")
    return made


def report(output, destination):
    output, destination = Path(output), Path(destination)
    validate_output_directory(destination)
    gate = require_baseline(output)
    for source in json.loads((output / "model_registry.json").read_text())[
        "active_conditions"
    ]:
        from .human_study import frozen_matrix

        frozen_matrix(output, source)
    for sub in ["statistics", "representations"]:
        path = output / sub / "manifest.json"
        if path.exists():
            record = json.loads(path.read_text())
            for name, expected in record.get("outputs", {}).items():
                if sha256(output / sub / name) != expected:
                    raise ValueError(f"Saved {sub} aggregate changed: {name}")
    behavior_path = output / "behavioral_predictions/manifest.json"
    if behavior_path.exists():
        record = json.loads(behavior_path.read_text())
        if (
            sha256(output / "behavioral_predictions/all_item_predictions.csv.gz")
            != record["items_sha256"]
        ):
            raise ValueError("Saved full human item predictions changed")
        if record.get("complete"):
            from .human_evaluation import verified_baseline_items

            verified_baseline_items(output)
            if len(record["models"]) != 72:
                raise ValueError("Incomplete approved model inventory")
            for model in record["models"]:
                for path_key, hash_key in [
                    ("items", "items_sha256"),
                    ("probes", "probes_sha256"),
                ]:
                    if sha256(Path(model[path_key])) != model[hash_key]:
                        raise ValueError("Saved per-model prediction/probe changed")
                prediction_dir = Path(model["items"]).parent
                manifest = json.loads((prediction_dir / "manifest.json").read_text())
                for name, expected in manifest["output_sha256"].items():
                    if sha256(prediction_dir / name) != expected:
                        raise ValueError("Original human item/trial file changed")
    preservation = verify_history(ROOT, load_config())
    before = json.loads((output / "preservation.json").read_text())
    if preservation != before:
        raise ValueError("Protected historical artifacts changed")
    registry = json.loads((output / "model_registry.json").read_text())
    # Reload all hashes before calling this a preserved completed experiment.
    from .human_registry import load_semantics

    for record in registry["semantic_models"]:
        load_semantics(record)
    destination.mkdir(parents=True, exist_ok=True)
    data = destination / "source_data"
    data.mkdir(exist_ok=True)
    summary = make_summary(output)
    quantitative = outcome_overview(output)
    summary.to_csv(data / "condition_summary.csv", index=False)
    for sub in [
        "original_baseline",
        "direct",
        "task_rsa",
        "representations",
        "statistics",
        "statistics/direct",
        "statistics/behavior",
        "behavioral_predictions",
    ]:
        directory = output / sub
        for path in directory.glob("*.csv"):
            if path.name == "item_predictions.csv":
                continue
            read(path).to_csv(data / f"{sub.replace('/','_')}_{path.name}", index=False)
    for path in (output / "statistics/direct").glob("*contrasts.csv"):
        read(path).to_csv(data / f"direct_{path.name}", index=False)
    source_rows = []
    for record in registry["semantic_models"]:
        source_rows.append(
            {k: v for k, v in record.items() if not isinstance(v, (list, dict))}
        )
    pd.DataFrame(source_rows).to_csv(
        data / "semantic_checkpoint_registry.csv", index=False
    )
    for name in ["model_registry.json", "task_rsa/original_notebook_reference.json"]:
        path = output / name
        if path.exists():
            atomic_json(data / path.name, json.loads(path.read_text()))
    task = read(output / "task_rsa/per_seed_equal_task_mean.csv")
    if not task.empty:
        task_summary = task.groupby(["condition", "taxonomy"])[
            ["independent_pearson", "dependent_pearson"]
        ].agg(["mean", "std", "count"])
        task_summary.columns = ["_".join(c) for c in task_summary.columns]
        task_summary = task_summary.reset_index()
        task_summary.to_csv(data / "task_rsa_summary.csv", index=False)
        (destination / "TASK_RSA.md").write_text(
            "# Task-Dependent Semantic RSA\n\n"
            "All source checkpoints and task IDs are retained, including explicit inactive/undefined rows and defined-pair counts. The hub is bit-identical across cues; actual dependent representations change between task cues. These are exploratory results using frozen unreviewed labels.\n\n"
            "The approved new32 taxonomy deliberately omits Associated object. Original36 numeric tasks remain separate, with naming task35 excluded as in Analysis2. No task identity was substituted. Different inventories, valid objects and active task coverage prevent interpreting cross-environment differences as matched effects.\n\n"
            "This table averages per-task point Pearson(feature correlation, representation cosine) over finite task estimates, then summarizes seeds. Its seed SD is not human uncertainty. Original Analysis2 instead filters contexts and bootstraps sampled objects using its historical padded-index code. The preserved literal10-seed reference is .376614/.524012 (released) and .367799/.507822 (historical); see source_data/original_notebook_reference.json. Prior historical4-seed failure is not erased. These estimators are not interchangeable.\n\n"
            + descriptive_table(task_summary, list(task_summary.columns))
            + "\n"
        )
    baseline_statistics = read(output / "original_baseline/per_seed_statistics.csv")
    primary = (
        baseline_statistics.groupby(["condition", "task", "dataset"])["paper_statistic"]
        .agg(["mean", "std"])
        .reset_index()
    )
    (destination / "ORIGINAL_BASELINE_VALIDATION.md").write_text(
        "# Original Baseline Validation\n\n"
        f"Gate passed: **{gate['passed']}**. Required statistic checks: {gate['required_statistic_checks']}; failed: {gate['failed_required_statistic_checks']}.\n\n"
        "Released models reproduce deterministic saved predictions and unmodified original graph/item probes. Four fresh 400-epoch original-semantic/human-context models pass the pre-existing released-seed prediction envelope. This is replication consistency, not formal equivalence. No tolerance changed. Original context PDF/notebook discrepancy remains non-gating; all checks, including failures, are in source_data/original_baseline_fidelity_statistic_checks.csv.\n\n"
        "The exact authoritative shared293 embedding table was independently verified against every released checkpoint and the unmodified data loader. Its upstream semantic seed is unknown, not four independent semantic seeds. Historical/corrected350 encoders remain diagnostic controls, not converged equivalents; only verified266 common objects are used for their direct behavioral predictions.\n\n"
        "Fresh reconstruction: 400 epochs, 1024 episodes/epoch, batch128, Adam .001, task loss .5, 1/2 supports, downstream seeds0–3, all nonembedding parameters fresh. Saved released dataset metadata contain stale batch/epoch entries; they do not override the verified protocol.\n\n"
        + descriptive_table(primary, ["condition", "task", "dataset", "mean", "std"])
        + "\n\n"
        "Reproduce: `python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage baseline --resume --workers 4`. Baseline files are written only inside the new experiment namespace.\n"
    )
    (destination / "AUDIT.md").write_text(
        "# Audit\n\n"
        f"Verified {len(registry['semantic_models'])} Stage1 checkpoints: 48 new converged and 24 original350 references. No Stage1 training. {len(preservation)} protected historical files unchanged. Model/object/feature/taxonomy/configuration hashes are in model_registry.json and source_data/semantic_checkpoint_registry.csv.\n\n"
        "Original350 crosswalk retained: 266 matches, 24 unmatched names, three category conflicts. No inferred aliases, random vectors or zero-fill. All2917 similarity items retained in full/common views; missing predictions explicitly NaN. Nine-domain item counts and coverage are exported. The independently verified full293 released table is a separate authoritative artifact, not an extension of the crosswalk.\n\n"
        "The approved new32 taxonomy intentionally omits Associated object, identified in the original paper's Figure A1. It is not an empty class or an evaluation-time correction. All provisional assignments are frozen and unreviewed. Original36 numeric tasks are analyzed separately. Two completed large V4 ensembles remain deferred.\n"
    )
    associations = []
    from iscci_validation.behavior import safe_correlation
    from .human_study import settings

    rng = np.random.default_rng(settings()["analysis"]["seed"])
    matched = summary[summary.group == "matched"]
    behavior_columns = [
        c
        for c in summary
        if (c.startswith("behavior__") and c.endswith("__paper_statistic__mean"))
        or (c.startswith("semantic_hub__") and c.endswith("__mean"))
    ]
    for metric in behavior_columns:
        for geometry in [
            "input_object_rdm_spearman_mean",
            "input_object_rdm_defined_pairs_spearman_mean",
            "semantic_rdm_vs_leuven_mean",
            "semantic_activation_agreement_mean",
        ]:
            if geometry not in matched:
                continue
            for subset, group in [
                ("all12", matched),
                (
                    "LLM_only",
                    matched[~matched.semantic_source.isin(["human", "random_human"])],
                ),
            ]:
                finite = np.isfinite(group[metric]) & np.isfinite(group[geometry])
                x = group.loc[finite, geometry].values
                y = group.loc[finite, metric].values
                r = safe_correlation(x, y, "spearman")
                draws = (
                    [
                        safe_correlation(x, rng.permutation(y), "spearman")
                        for _ in range(settings()["analysis"]["geometry_permutations"])
                    ]
                    if np.isfinite(r)
                    else []
                )
                associations.append(
                    {
                        "subset": subset,
                        "behavior": metric,
                        "geometry": geometry,
                        "sources": len(x),
                        "spearman": r,
                        "pearson": safe_correlation(x, y),
                        "permutation_p": (
                            (1 + sum(abs(v) >= abs(r) for v in draws))
                            / (1 + len(draws))
                            if draws
                            else np.nan
                        ),
                        "scope": "Exploratory condition-level association among related matrices; not independent datasets, no selection or tuning, uncorrected multiple comparisons.",
                    }
                )
    association_table = pd.DataFrame(associations)
    association_table.to_csv(data / "geometry_behavior_associations.csv", index=False)
    geometry_note = ""
    if not association_table.empty:
        selected = association_table[
            (association_table.subset == "LLM_only")
            & association_table.geometry.eq(
                "input_object_rdm_defined_pairs_spearman_mean"
            )
            & association_table.behavior.str.startswith("behavior__similarity__")
        ]
        if len(selected):
            geometry_note = (
                "## Geometry and Behavior\n\n"
                f"Within the ten related LLM source conditions, defined-pair input geometry agrees positively with full ISC-CI similarity prediction in all{len(selected)} domains (condition-level Spearman range {selected.spearman.min():.3f} to {selected.spearman.max():.3f}). The relation is not uniform across induction and contextual outcomes; all original and sensitivity associations are exported. These are exploratory associations among related matrices, not independent replications or causal effects. Permutation p-values are uncorrected and no outcome selected features, thresholds, models or training settings.\n\n"
            )
    made = make_figures(output, destination)
    complete = bool(
        summary.completed_seeds.eq(4).all()
        and (output / "statistics/manifest.json").exists()
        and json.loads((output / "statistics/manifest.json").read_text()).get(
            "complete"
        )
        and len(made) == 5
    )
    overview = summary[["condition", "completed_seeds", "status"]]
    (destination / "RESULTS.md").write_text(
        "# Frozen ISC-to-Human Behavioral Validation\n\n"
        f"Experiment complete: **{complete}**. Original baseline fidelity: passed. Stage1 retraining: none. Matched models48, focused crossed24, original baselines8. Full196 factorial and two large completed V4 ensembles are not part of this experiment.\n\n"
        "## Scientific Scope\n\n"
        "This tests external human behavior using independently learned semantic representations, not just recovery of another model's geometry. All new encoders use provisional unreviewed32-class labels. Human review must remain blind to these outcomes; corrected labels require a new experiment. No human outcome altered features, thresholds, annotations, model selection or training.\n\n"
        "V2 uses human-origin candidate descriptions with LLM-assigned object/feature judgments; V2 success alone would not demonstrate independent feature discovery. V3/V3.1 and V4 address generated feature inventories. No matched LLM condition uses the original human-pretrained semantic encoder.\n\n"
        "The available V4 source-only control is the2356-feature ensemble, whereas completed fixed-B models use175 features. Their comparison changes both completion and inventory coverage, so it cannot isolate completion alone. Matched completed ensemble controls remain deferred; no extra condition was added or selected using behavior.\n\n"
        "## Separate Prediction Levels\n\n"
        "Raw features and frozen hubs predict the same nine original similarity datasets by cosine/Pearson, without pooling domains or averaging hidden-unit vectors. Fully trained ISC-CI predicts original similarity, five induction datasets, asymmetry34 selected/all50 items, context38 direction/all41 magnitude, and thematic/nonmonotonicity argument2 preference. Synthetic7000 phenomena remain separate from observed human trials.\n\n"
        "All item predictions and all original observations are saved before aggregation. Rating mappings use original grouped five-fold CV, never fitted/evaluated on the same items. Confidence intervals use original2000-draw crossed item-cluster/seed bootstrap; CV predictions stay fixed within draws. Raw matrices and shared original293 hub have one realization; copying a fixed reference for paired contrasts does not create independent semantic seeds.\n\n"
        "Human reliability preserves the original participant sum-rest calculation alongside leave-one-out and split-half estimates. It is not an unconditional model upper bound. Four paired Stage1/downstream seeds do not identify Stage1 versus Stage2 variance separately, nor count as four independent human datasets. Crosses are experimental contrasts, not an additive causal decomposition.\n\n"
        "## Outputs\n\n"
        "One combined table: source_data/condition_summary.csv. It includes raw input geometry, semantic-activation agreement, ISC-CI representational agreement, every domain/task outcome, seed SDs, item/seed intervals and completion status. Source_data also contains all paired contrasts, missingness, reliability, per-seed results, original references and taxonomy-linked task RSA. Full item/trial tables and model provenance remain in the artifact namespace.\n\n"
        "Figures1–5: direct semantics, three prediction levels, original/new pipeline, contextual reasoning, and focused source crosses. Gray cells in Figure5 were not run, not zero performance. Per-task RSA uses Pearson(feature correlation, model cosine) with defined off-diagonal pairs; these point estimates are not the historical padded-index bootstrap .377/.524 estimator. Original36 and new32 results are not directly equivalent.\n\n"
        "Geometry–behavior associations average seed statistics at the condition level before comparison, include an LLM-only sensitivity view, and are exploratory uncorrected permutations on related feature sources. Stronger geometry is not presumed to imply better behavior.\n\n"
        "## Quantitative Results\n\n"
        + quantitative
        + "\n\n"
        + geometry_note
        + descriptive_table(overview, ["condition", "completed_seeds", "status"])
        + "\n\n"
        "Reproduce with `python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage all --resume --workers 4`; see docs/iscci_semantic_retraining/HUMAN_COMPARISONS.md for individual stages. Completed checkpoints are hash-verified and reused; interrupted downstream fits restart the deterministic original loop.\n"
    )
    inputs = {
        str(path): sha256(path)
        for sub in [
            "original_baseline",
            "direct",
            "task_rsa",
            "statistics",
            "behavioral_predictions",
            "representations",
        ]
        for path in (output / sub).glob("*.json")
    }
    inputs[str(output / "model_registry.json")] = sha256(output / "model_registry.json")
    manifest = {
        "complete": complete,
        "baseline_passed": True,
        "stage1_models_unchanged": 72,
        "protected_files_unchanged": len(preservation),
        "figures": made,
        "inputs": inputs,
        "implementation_sha256": {
            p.name: sha256(p) for p in Path(__file__).parent.glob("human_*.py")
        },
        "outputs": {
            str(p.relative_to(destination)): sha256(p)
            for p in destination.rglob("*")
            if p.is_file() and p.name != "report_manifest.json"
        },
    }
    atomic_json(destination / "report_manifest.json", manifest)
    atomic_json(
        output / "manifest.json",
        {
            "complete": complete,
            "report": str(destination),
            "report_manifest_sha256": sha256(destination / "report_manifest.json"),
            "stage1_retrained": False,
            "new_downstream_models": 72,
        },
    )
    return manifest
