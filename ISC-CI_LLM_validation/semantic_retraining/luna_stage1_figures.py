"""Read-only figures for full-domain ISC Stage 1; never train or collect labels."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import torch

from isc_cleanroom_independent_scoring import cosine_matrix, score_trials
from summarize_isc_training import hub as checkpoint_hub, rank_agreement
from iscci_validation.behavior import safe_correlation
from .encoder_report import mean_interval
from .inventory import load_matrix, sha256
from .isc_remediation import mapping_variants, CONFIG as MAPPING_CONFIG
from .original_isc import original_dataset
from .provenance import atomic_json
from .report_results import save_figure

ROOT = Path(__file__).resolve().parents[2]
VALIDATION = ROOT / "ISC-CI_LLM_validation"
SOURCE = VALIDATION / "upstream/IntegratedSemanticsControl"
HUMAN = "human_stage1_350_original_tasks_fulltargets"
RELEASED = "released_original_isc"
LITERAL = "literal_original_human_retrain"
LUNA = ["v3_A", "v3_B", "v3_C", "v3_1_A", "v3_1_B", "v3_1_C"]
COHORT = [HUMAN, *LUNA]
ORDER = [RELEASED, LITERAL, *COHORT]
LABELS = {
    HUMAN: "Full human (corrected)", RELEASED: "Released ISC (10 seeds)",
    LITERAL: "Literal human retrain (10 seeds)",
    **{c: c.replace("v3_1_", "Luna V3.1 ").replace("v3_", "Luna V3 ") for c in LUNA},
}
COLORS = dict(zip(ORDER, ["#50545b", "#90969e", "#15191e", "#15806d",
                          "#3679b7", "#c34c68", "#8a65ad", "#ba8124", "#507d36"]))
DEFAULT_RUN = ROOT / "artifacts/isc_stage1_luna_automated_20261123_v2"
DEFAULT_OUTPUT = VALIDATION / "reports/luna_stage1_comparison_20261124_v2"
BOOTSTRAP_SEED = 20261124


def verify_hashes(sources):
    for name, expected in sources.items():
        if sha256(Path(name)) != expected:
            raise ValueError("Preserved input changed: " + name)


def binary_matrix(path, ids):
    frame = load_matrix(Path(path))
    if set(frame.index) != set(ids) or len(frame) != len(ids):
        raise ValueError("Original object inventory mismatch: " + str(path))
    return frame.loc[ids].to_numpy(dtype=np.float64)


def verified_hub(path, state, ids, names):
    with np.load(path, allow_pickle=False) as saved:
        if list(saved["object_ids"]) != list(ids) or list(saved["original_names"]) != list(names):
            raise ValueError("Representation object order changed")
        values = saved["hub"].copy()
    if values.shape != (len(ids), 64) or not np.isfinite(values).all():
        raise ValueError("Invalid saved hub")
    if not np.array_equal(values, checkpoint_hub(state)):
        raise ValueError("Saved hub differs from its own checkpoint")
    return values


def reference_rdm(rdms, omit=None):
    values = [v for seed, v in rdms.items() if seed != omit]
    if not values:
        raise ValueError("Reference needs at least one other seed")
    return np.mean(np.stack(values), axis=0)


def geometry_scores(rdms, human_norms):
    rows = []
    for condition, seeds in rdms.items():
        for seed, values in seeds.items():
            human = reference_rdm(rdms[HUMAN], seed if condition == HUMAN else None)
            released = reference_rdm(rdms[RELEASED], seed if condition == RELEASED else None)
            rows.append(dict(
                condition=condition, seed=seed, object_pairs=len(values),
                human_norm_rho=rank_agreement(values, human_norms)["rho"],
                human_hub_rho=rank_agreement(values, human)["rho"],
                released_hub_rho=rank_agreement(values, released)["rho"],
                self_consistency_rho=rank_agreement(values, reference_rdm(seeds, seed))["rho"],
            ))
    return pd.DataFrame(rows)


def trial_predictions(similarity, trials, variants, condition, seed):
    return score_trials(similarity, trials, variants, condition, seed)


def original_trials(path):
    trials = pd.read_csv(path)
    if len(trials) != 234 or trials.tname.duplicated().any():
        raise ValueError("Original 234 unique human trials required")
    if sorted(trials.groupby("ttype").size()) != [39] * 6:
        raise ValueError("Original triplet type coverage changed")
    return trials


def summarize_trials(frame, repetitions=2000):
    rows = []
    for (condition, variant), group in frame.groupby(["group", "variant"], sort=False):
        if group.duplicated(["seed", "item"]).any():
            raise ValueError("Duplicate item predictions")
        matrix = group.pivot(index="seed", columns="item", values="correct")
        if matrix.isna().any().any():
            raise ValueError("Seeds must have identical items")
        interval = mean_interval(matrix.values, repetitions, BOOTSTRAP_SEED)
        correlations = [safe_correlation(g.margin, g.observed_O1) for _, g in group.groupby("seed")]
        spearman = [safe_correlation(g.margin, g.observed_O1, "spearman") for _, g in group.groupby("seed")]
        rows.append(dict(
            condition=condition, variant=int(variant), agreement=interval.pop("mean"),
            **interval, margin_pearson_r=float(np.mean(correlations)),
            margin_spearman_r=float(np.mean(spearman)),
            human_choice_agreement=float(np.where(group.prediction == group.O1,
                                                  group.observed_O1, 1 - group.observed_O1).mean()),
            ties=int((group.margin == 0).sum()),
            tie_rate=float((group.margin == 0).mean()),
        ))
    return pd.DataFrame(rows)


def _snapshot_previous():
    directory = VALIDATION / "reports/isc_training_completed_20261122_v1"
    verification = json.loads((directory / "verification.json").read_text())
    sources = dict(verification["source_hashes"])
    for name, expected in json.loads((directory / "output_manifest.json").read_text()).items():
        sources[str(directory / name)] = expected
    verify_hashes(sources)
    return sources


def _capture(path, sources, expected=None):
    actual = sha256(path)
    if expected is not None and actual != expected:
        raise ValueError("Saved input hash mismatch: " + str(path))
    sources[str(Path(path).resolve())] = actual


def _load(run, sources):
    from leuven_expansion import luna_automated as auto

    objects = auto.canonical_objects()
    ids = [o["object_id"] for o in objects]
    names = [o["original_name"] for o in objects]
    metadata = pd.read_csv(SOURCE / "data/leuven_size.csv")
    if metadata.name.tolist() != names:
        raise ValueError("Original metadata order changed")
    for relative, expected in auto.config()["original_isc_sha256"].items():
        _capture(SOURCE / relative, sources, expected)
    _capture(ROOT / "configs/stage1_luna_automated.json", sources)
    _capture(run / "semantic_matrices_manifest.json", sources)
    manifest = json.loads((run / "semantic_matrices_manifest.json").read_text())
    if not manifest["complete"] or list(manifest["conditions"]) != LUNA:
        raise ValueError("Complete six-condition full-domain matrix handoff required")
    for name, expected in manifest["files"].items():
        _capture(run / name, sources, expected)
    data = original_dataset(SOURCE, corrected=True)
    if data.values.shape != (350, 2896) or data.object_ids != names:
        raise ValueError("Full Stage 1 human environment required")
    raw = {HUMAN: data.values[:, :2541].astype(float)}
    for c in LUNA:
        raw[c] = binary_matrix(run / f"finalized/generate/{c}_source_only.csv", ids)
    _capture(run / "training/summary.json", sources)
    summary = json.loads((run / "training/summary.json").read_text())
    if {(r["condition"], r["seed"]) for r in summary} != {(c, s) for c in COHORT for s in range(4)} or len(summary) != 28:
        raise ValueError("Exactly 28 completed full-domain training records required")
    hubs, training, curves = {}, [], []
    for c in COHORT:
        hubs[c] = {}
        for seed in range(4):
            folder = run / f"training/{c}/seed_{seed}"
            _capture(folder / "complete.json", sources)
            _capture(folder / "protocol.json", sources)
            record = json.loads((folder / "complete.json").read_text())
            protocol = json.loads((folder / "protocol.json").read_text())
            if not record["complete"] or record["condition"] != c or record["seed"] != seed:
                raise ValueError("Incorrect training identity")
            if protocol["matrix_manifest_sha256"] != sources[str((run / "semantic_matrices_manifest.json").resolve())]:
                raise ValueError("Wrong matrix handoff")
            if protocol["recipe"] != manifest["training_recipe"]:
                raise ValueError("Training recipes differ")
            for name, expected in record["files"].items():
                _capture(folder / name, sources, expected)
            state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            if not all(torch.isfinite(v).all() for v in state.values()):
                raise ValueError("Nonfinite checkpoint")
            hubs[c][seed] = verified_hub(folder / "semantic_representations.npz", state, ids, names)
            history = json.loads((folder / "learning_curves.json").read_text())
            if history["epochs"] != list(range(31)):
                raise ValueError("Incomplete training curve")
            frame = pd.DataFrame(history)
            frame["condition"], frame["seed"] = c, seed
            curves.extend(frame.to_dict("records"))
            exposure = record["exposure"]
            training.append(dict(
                condition=c, seed=seed, objects=350, semantic_features=raw[c].shape[1],
                positive_cells=int(raw[c].sum()), density=float(raw[c].mean()),
                patterns=exposure["valid_patterns"], final_bce=record["final_bce"],
                final_all_output_recall=history["all_output_positive_recall_at_0_5"][-1],
                automated_task_labels=c != HUMAN,
            ))
    for c in [RELEASED, LITERAL]:
        hubs[c] = {}
        for seed in range(10):
            path = (SOURCE / f"models/csc_model_{seed}.torch" if c == RELEASED else
                    VALIDATION / f"artifacts/isc_training_20261122_v1/models/original_human/seed_{seed}/checkpoint.pt")
            _capture(path, sources)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            state = saved.get("state_dict", saved)
            values = checkpoint_hub(state)
            if values.shape != (350, 64) or not np.isfinite(values).all():
                raise ValueError("Reference must cover all 350 original objects")
            hubs[c][seed] = values
    return metadata, raw, hubs, pd.DataFrame(training), pd.DataFrame(curves)


def _seed_summary(per_seed, repetitions):
    rows = []
    for condition, group in per_seed.groupby("condition", sort=False):
        for metric in ["human_norm_rho", "human_hub_rho", "released_hub_rho", "self_consistency_rho"]:
            interval = mean_interval(group[metric].to_numpy()[:, None], repetitions, BOOTSTRAP_SEED)
            rows.append(dict(condition=condition, metric=metric, **interval,
                             seed_sd=float(group[metric].std()), ci_scope="seeds only; fixed 350-object inventory"))
    return pd.DataFrame(rows)


def _dot_panel(ax, frame, conditions, metric, title, xlim=None):
    for i, c in enumerate(conditions):
        row = frame[(frame.condition == c) & (frame.metric == metric)].iloc[0]
        ax.plot([row.ci_low, row.ci_high], [i, i], color=COLORS[c], linewidth=1.8)
        ax.scatter(row["mean"], i, s=35, color=COLORS[c], zorder=3)
    ax.set(yticks=np.arange(len(conditions)), yticklabels=[LABELS[c] for c in conditions],
           title=title, xlabel="Spearman rho")
    ax.invert_yaxis()
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", alpha=.2)


def external_legend(ax, ncol=2, fontsize=8):
    return ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=ncol,
                     fontsize=fontsize, frameon=False)


def make_figures(destination, summary, raw_table, pairwise, curves, training, trials, human_agreement):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    out = destination / "figures"
    made = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), layout="constrained")
    for i, c in enumerate(COHORT):
        row = raw_table[raw_table.condition == c].iloc[0]
        axes[0].scatter(row.rho, i, color=COLORS[c], s=40)
    axes[0].set(yticks=np.arange(len(COHORT)), yticklabels=[LABELS[c] for c in COHORT],
                xlabel="Spearman rho", title="Raw features vs. full human norms", xlim=(0, 1.03))
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=.2)
    _dot_panel(axes[1], summary, ORDER, "human_hub_rho", "Learned hub vs. corrected human", (0, 1.03))
    _dot_panel(axes[2], summary, ORDER, "released_hub_rho", "Learned hub vs. released ISC", (0, 1.03))
    fig.suptitle("Full-domain ISC Stage 1 | 350 objects\nHub intervals: 95% seed bootstrap; own-reference comparisons leave one seed out", fontsize=13)
    save_figure(fig, "01_geometry_agreement", out)
    made.append("01_geometry_agreement")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    for ax, level, order, title in [(axes[0], "raw", COHORT, "Raw object geometry"),
                                    (axes[1], "hub", ORDER, "Learned hub geometry (mean RDMs)")]:
        table = pairwise[pairwise.level == level].pivot(index="condition_a", columns="condition_b", values="rho").loc[order, order]
        image = ax.imshow(table, vmin=0, vmax=1, cmap="viridis")
        ax.set(xticks=range(len(order)), yticks=range(len(order)),
               xticklabels=[LABELS[c] for c in order], yticklabels=[LABELS[c] for c in order], title=title)
        ax.tick_params(axis="x", labelrotation=55, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for i in range(len(order)):
            for j in range(len(order)):
                value = table.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value < .55 else "black")
    fig.colorbar(image, ax=axes, label="Spearman correlation of object-pair cosine distances", shrink=.65)
    fig.suptitle("Between-condition comparisons | mean distances, never mean hidden coordinates", fontsize=13)
    save_figure(fig, "02_between_condition_geometry", out)
    made.append("02_between_condition_geometry")

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), layout="constrained")
    variants = sorted(trials.variant.unique())
    markers = ["o", "s", "^", "D"]
    for ax, level, conditions in [(axes[0], "raw", COHORT), (axes[1], "hub", ORDER)]:
        for i, c in enumerate(conditions):
            for j, variant in enumerate(variants):
                row = trials[(trials.condition == f"{level}:{c}") & (trials.variant == variant)].iloc[0]
                y = i + (j - (len(variants) - 1) / 2) * .16
                ax.plot([row.ci_low, row.ci_high], [y, y], color=COLORS[c], alpha=.5, linewidth=.8)
                ax.scatter(row.agreement, y, color=COLORS[c], marker=markers[j], s=22,
                           label=f"Mapping variant {variant}" if i == 0 else None)
        ax.axvline(.5, color="#999999", linestyle=":", linewidth=.9)
        ax.axvline(human_agreement, color="#555555", linestyle="--", linewidth=.9)
        ax.set(yticks=range(len(conditions)), yticklabels=[LABELS[c] for c in conditions],
               xlabel="Agreement with human majority", title="Raw features" if level == "raw" else "Learned hub")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.15)
    external_legend(axes[1])
    fig.suptitle("Original ISC human triplets | 234 items\n95% item/seed bootstrap; four frozen mapping variants shown separately", fontsize=13)
    save_figure(fig, "03_original_human_triplets", out)
    made.append("03_original_human_triplets")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), layout="constrained")
    for c in COHORT:
        frame = curves[curves.condition == c]
        values = frame.pivot(index="seed", columns="epochs", values="all_output_positive_recall_at_0_5")
        axes[0].plot(values.columns, values.mean(), color=COLORS[c], label=LABELS[c])
        axes[0].fill_between(values.columns, values.min(), values.max(), color=COLORS[c], alpha=.12)
    axes[0].set(title="Native positive-target recall", xlabel="Epoch", ylabel="Recall (semantic + auxiliary)", ylim=(0, 1.03))
    external_legend(axes[0], fontsize=7)
    for i, c in enumerate(COHORT):
        g = training[training.condition == c]
        axes[1].barh(i, g.semantic_features.iloc[0], color=COLORS[c])
        axes[2].scatter(g.final_bce, np.full(len(g), i) + np.linspace(-.12, .12, len(g)), color=COLORS[c], s=28)
    for ax in axes[1:]:
        ax.set(yticks=range(len(COHORT)), yticklabels=[LABELS[c] for c in COHORT])
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.15)
    axes[1].set(title="Semantic feature inventories", xlabel="Features (auxiliary excluded)")
    axes[2].set(title="Final true optimized BCE", xlabel="BCE per output cell (log scale)", xscale="log")
    fig.suptitle("Training diagnostics | 30 epochs, four seeds per condition\nBCE is inventory-dependent; low loss is not evidence of human validity", fontsize=13)
    save_figure(fig, "04_training_and_inventory", out)
    made.append("04_training_and_inventory")
    return made


def run(run_directory, destination, repetitions=2000):
    torch.set_num_threads(1)
    run_directory, destination = Path(run_directory).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("Use a new versioned output directory; prior reports are immutable")
    sources = _snapshot_previous()
    metadata, raw, hubs, training, curves = _load(run_directory, sources)
    trial_path = SOURCE / "data/leuven_triplets_meanagree.csv"
    aliases = VALIDATION / json.loads(MAPPING_CONFIG.read_text())["aliases"]
    for path in [trial_path, MAPPING_CONFIG, aliases]:
        _capture(path, sources)
    trials = original_trials(trial_path)
    variants = {str(i): dict(label=label, indices=mapping) for i, (label, mapping) in enumerate(
        mapping_variants(metadata, set(trials[["head", "O1", "O2"]].to_numpy().ravel())))}
    raw_rdms = {c: pdist(values, "cosine") for c, values in raw.items()}
    rdms = {c: {s: pdist(values, "cosine") for s, values in seeds.items()} for c, seeds in hubs.items()}
    if not all(np.isfinite(v).all() for v in [*raw_rdms.values(), *[v for seeds in rdms.values() for v in seeds.values()]]):
        raise ValueError("Undefined cosine geometry; no imputation permitted")
    per_seed = geometry_scores(rdms, raw_rdms[HUMAN])
    summary = _seed_summary(per_seed, repetitions)
    raw_table = pd.DataFrame([dict(condition=c, objects=350, **rank_agreement(v, raw_rdms[HUMAN])) for c, v in raw_rdms.items()])
    pairwise = []
    for level, matrices in [("raw", raw_rdms), ("hub", {c: reference_rdm(seeds) for c, seeds in rdms.items()})]:
        for a, left in matrices.items():
            for b, right in matrices.items():
                pairwise.append(dict(level=level, condition_a=a, condition_b=b, **rank_agreement(left, right)))
    predictions = []
    trial_records = trials.to_dict("records")
    for c, values in raw.items():
        predictions.extend(trial_predictions(cosine_matrix(values), trial_records, variants, f"raw:{c}", 0))
    for c, seeds in hubs.items():
        for seed, values in seeds.items():
            predictions.extend(trial_predictions(cosine_matrix(values), trial_records, variants, f"hub:{c}", seed))
    predictions = pd.DataFrame(predictions)
    trial_summary = summarize_trials(predictions, repetitions)
    destination.mkdir(parents=True)
    data = destination / "source_data"
    data.mkdir()
    for name, frame in dict(geometry_per_seed=per_seed, geometry_summary=summary,
                             raw_geometry=raw_table, pairwise_geometry=pd.DataFrame(pairwise),
                             training_metrics=training, learning_curves=curves,
                             triplet_item_predictions=predictions, triplet_summary=trial_summary,
                             original_human_triplets=trials, object_order=metadata).items():
        frame.to_csv(data / f"{name}.csv", index=False)
    atomic_json(data / "mapping_variants.json", variants)
    combined = []
    for c in ORDER:
        learned = trial_summary[trial_summary.condition == f"hub:{c}"]
        train = training[training.condition == c]
        input_geometry = raw_table[raw_table.condition == c]
        row = dict(condition=c, seeds=len(hubs[c]), objects=350,
                   semantic_features=raw[c].shape[1] if c in raw else 2541,
                   raw_norm_rho=float(input_geometry.rho.iloc[0]) if len(input_geometry) else None,
                   triplet_accuracy_mapping_min=float(learned.agreement.min()),
                   triplet_accuracy_mapping_max=float(learned.agreement.max()),
                   mean_final_bce=float(train.final_bce.mean()) if len(train) else None,
                   mean_final_all_output_recall=float(train.final_all_output_recall.mean()) if len(train) else None)
        for _, value in summary[summary.condition == c].iterrows():
            for field in ["mean", "ci_low", "ci_high", "seed_sd"]:
                row[f"{value.metric}_{field}"] = value[field]
        combined.append(row)
    pd.DataFrame(combined).to_csv(data / "condition_summary.csv", index=False)
    np.savez_compressed(data / "object_rdms.npz", **{
        **{f"raw__{c}": v for c, v in raw_rdms.items()},
        **{f"hub__{c}__seed_{s}": v for c, seeds in rdms.items() for s, v in seeds.items()},
    })
    made = make_figures(destination, summary, raw_table, pd.DataFrame(pairwise), curves, training,
                        trial_summary, float(trials.pMaj.mean()))
    _write_report(destination, summary, raw_table, trial_summary, training, trials)
    for path in [VALIDATION / "plot_luna_stage1_comparisons.py",
                 VALIDATION / "requirements-figures.txt",
                 VALIDATION / "tests/test_luna_stage1_figures.py"]:
        _capture(path, sources)
    for module in [sys.modules[__name__], sys.modules[checkpoint_hub.__module__],
                   sys.modules[score_trials.__module__], sys.modules[mean_interval.__module__],
                   sys.modules[save_figure.__module__], sys.modules[mapping_variants.__module__],
                   sys.modules[load_matrix.__module__], sys.modules[original_dataset.__module__],
                   sys.modules[safe_correlation.__module__]]:
        _capture(Path(module.__file__), sources)
    verify_hashes(sources)
    atomic_json(destination / "figure_manifest.json", dict(
        protocol="full-domain-luna-isc-stage1-comparison-2", complete=True,
        trained_models=28, reference_models=20, objects=350, object_pairs=61075,
        human_trials=len(trials), mapping_variants=len(variants), repetitions=repetitions,
        bootstrap_seed=BOOTSTRAP_SEED, figures=made, sources=sources,
        command=sys.argv, python=platform.python_version(),
        versions={name: __import__(name).__version__ for name in ["numpy", "scipy", "torch", "pandas", "matplotlib"]},
        output_hashes={str(p.relative_to(destination)): sha256(p) for p in destination.rglob("*") if p.is_file()},
        blocked_panels=["Full-domain V2 unavailable", "V4 deferred", "New ISC-CI transfer and original contextual behavioral tasks not evaluated"],
        invariants=["No retraining, API requests, feature filtering or label changes", "Original inputs and previous scientific artifacts unchanged", "No averaging or aligning independently initialized hidden coordinates"],
    ))
    return dict(complete=True, output_directory=str(destination), figures=made)


def _write_report(destination, geometry, raw, trials, training, observations):
    def estimate(condition, metric):
        row = geometry[(geometry.condition == condition) & (geometry.metric == metric)].iloc[0]
        return f"{row['mean']:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]"

    def accuracy(condition):
        selected = trials[trials.condition == f"hub:{condition}"]
        return f"{selected.agreement.min():.1%}-{selected.agreement.max():.1%}"

    luna_geometry = geometry[(geometry.condition.isin(LUNA)) & (geometry.metric == "human_hub_rho")]
    best_geometry = luna_geometry.sort_values("mean").iloc[-1].condition
    luna_behavior = trials[trials.condition.isin([f"hub:{c}" for c in LUNA])]
    best_behavior = luna_behavior.groupby("condition").agreement.mean().idxmax().split(":", 1)[1]
    lines = ["# Full-Domain ISC Stage 1 Comparisons", "", "## Scope", "",
             "The completed 350-object cohort: full-human corrected targets and six Luna V3/V3.1 source-only conditions, four seeds each (28 models). Released ISC and preserved literal-human retrains supply ten-seed references each. This is ISC semantic pretraining, not a new ISC-CI evaluation.", "",
             "## Summary", "",
             "| Condition | Features | Raw vs norms | Hub vs corrected human (95% seed CI) | Hub vs released (95% seed CI) | Human triplet accuracy range |",
             "| --- | ---: | ---: | --- | --- | --- |"]
    for c in ORDER:
        own = training[training.condition == c]
        norm = raw[raw.condition == c]
        selected = trials[trials.condition == f"hub:{c}"]
        lines.append(f"| {LABELS[c]} | {int(own.semantic_features.iloc[0]) if len(own) else '2541 (literal targets)'} | "
                     f"{format(norm.rho.iloc[0], '.3f') if len(norm) else 'not assigned'} | "
                     f"{estimate(c, 'human_hub_rho')} | {estimate(c, 'released_hub_rho')} | "
                     f"{selected.agreement.min():.1%}-{selected.agreement.max():.1%} |")
    lines += ["", "Ranges above span four frozen stimulus-mapping variants, not confidence intervals. Full item/seed CIs for each variant are in `source_data/triplet_summary.csv` and Figure 3.", "",
              "## Main Findings", "",
              f"The corrected human-trained hub has mean agreement {estimate(HUMAN, 'released_hub_rho')} with the released ISC RDM reference. Its {accuracy(HUMAN)} human-triplet accuracy can be compared with the released individual-model mean ({accuracy(RELEASED)}), but neither reconstructed score reproduces the higher archived model-prediction accuracy. The unreleased original name correspondence remains a limitation; this report does not declare an exact behavioral replication.", "",
              f"{LABELS[best_geometry]} gives the strongest Luna learned-hub agreement with the corrected human ensemble: {estimate(best_geometry, 'human_hub_rho')}. {LABELS[best_behavior]} gives the highest Luna human-triplet accuracy ({accuracy(best_behavior)}). These descriptive rankings are not a significance claim or a basis for changing training/labels; geometric and behavioral rankings must be interpreted separately.", "",
              "Raw Luna features have many exact zero similarity margins. The pre-existing option-2 tie convention is retained, and tie counts/rates are saved rather than treating ties as confident distinctions. This is consistent with sparse, exact-string source-only inventories and is not evidence that missing associations have been adjudicated negative.", "",
              "The training figure shows substantially lower positive-target recall for several Luna conditions after the same 30 epochs, despite small per-cell BCE. Therefore these figures do not establish convergence equivalence. Inventory size, sparsity, positive example exposure and automatically reconstructed task assignments remain possible contributors; no follow-up training was launched.", "",
              "## Interpretation and Limits", "",
              "Raw cosine-distance geometry compares feature matrices with the corrected original 350 x 2541 human norms. Learned hub comparisons average RDMs, never hidden-unit coordinates. The human and released self-reference panels exclude the tested seed from their own reference ensemble. Hub CIs resample model seeds only: the 350 objects are a fixed census and 61,075 pair distances are not treated as independent observations.", "",
              "The human baseline restores original numeric task assignments and full targets; Luna uses automated reconstructed 33-class assignments. Those are not a verified reproduction of the historical feature-to-task dictionary. Feature inventories, positive-pair counts, sparsity, and gradient-step counts differ despite a common 30-epoch trainer. This is not a perfectly isolated feature-source manipulation. Luna unmentioned features are source-only absences, not V2-judged negatives, and automated uncertain task labels remain included.", "",
              "The original ISC triplet metric is binary majority-choice agreement from the sign of the difference between head-to-option cosine similarities, ties selecting option 2. We reuse the frozen 234 trials and existing scorer unchanged. Original renamed-object correspondence was not released: the existing investigator-approved reconstruction supplies four complete mapping variants. All are shown; none was selected using these outcomes. This is a mapping-sensitive reconstruction, not proof of exact reproduction of the paper's original item predictions. Margin Pearson/Spearman correlations with observed choice fractions are descriptive supplements. No mapping onto a rating/probability scale is fitted, and no in-sample rating error is reported.", "",
              "Triplet CIs reuse the existing crossed item/seed percentile bootstrap (2,000 draws by default). They condition on each mapping variant and resample whole triplets, not individual participants; shared objects induce dependence not fully modeled by this interval. Geometry CIs condition on fixed reference RDMs and do not independently resample their reference ensembles. Raw matrices have one realization, never four artificial seeds. The reported human majority fraction is an agreement reference, not a participant reliability/noise ceiling.", "",
              f"Original CSV mean human majority fraction: {observations.pMaj.mean():.4f}; archived model agreement: {observations.modAcc.mean():.4f}. The dashed Figure 3 line marks the former and the dotted line marks 0.5.", "",
              "Final true BCE comes from saved training completions and is not comparable without accounting for different output dimensions and sparsity. The native positive-recall curve pools semantic and auxiliary outputs. Its shaded region is the seed range, not a confidence interval. The original logged BCE has reversed arguments and is deliberately not presented as the optimized loss.", "",
              "V2, deferred V4, downstream ISC-CI contextual reasoning, intervention/nonmonotonicity, and control-learning simulations are not supplied by this report. No old reduced-domain predictions have been substituted. These figures neither retrain models nor trigger paid collection.", "",
              "## Figures", "",
              "1. `figures/01_geometry_agreement`: raw norm recovery and learned-hub alignment; 95% seed CIs.",
              "2. `figures/02_between_condition_geometry`: all pairwise raw/hub RDM agreements; descriptive fixed-cohort heatmaps.",
              "3. `figures/03_original_human_triplets`: raw and learned-hub majority-choice accuracy; all frozen mapping variants, 95% item/seed CIs.",
              "4. `figures/04_training_and_inventory`: saved recall curves, feature counts, and final true BCE; individual seeds retained.", "",
              "Each figure is saved as a 300-dpi PNG, PDF, and editable-text SVG. CSV source data, complete item predictions, RDM vectors, mappings, source hashes and output hashes accompany the figures."]
    (destination / "RESULTS.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error("At least 100 bootstrap draws required")
    print(json.dumps(run(args.run_dir, args.output_dir, args.bootstrap)))


if __name__ == "__main__":
    main()
