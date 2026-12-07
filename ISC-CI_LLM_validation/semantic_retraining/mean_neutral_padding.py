"""Context-path-only mean padding; no training or production scoring changes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iscci_validation.behavior import load_tasks, item_table
from iscci_validation.simulations import _paired_arguments, score_arguments
from .encoder_diagnostics import (
    ROOT,
    STUDY,
    DATA,
    CONDITIONS,
    load_reference,
    paired_trace,
    trace_arguments,
    preservation_snapshot,
    verify_original_sources,
)
from .encoder_report import mean_interval, LABELS
from .encoder_count_probe import probe_logits
from .inventory import sha256
from .provenance import atomic_json, validate_output_directory, run_lock
from .report_results import save_figure

VERSION = "isc-mean-neutral-padding-1"
PREVIOUS = ROOT / "artifacts/semantic_retraining_encoder_diagnostics_20261103"
DEFAULT_OUTPUT = ROOT / "artifacts/semantic_retraining_mean_neutral_padding_20261103"
DEFAULT_REPORT = ROOT / "reports/semantic_retraining_mean_neutral_padding_20261103"
METRICS = (
    "native_preference",
    "neutral_preference",
    "native_margin",
    "neutral_margin",
    "mean_shift_component",
    "ranking_changed",
    "context_change_norm",
    "dependent_change_norm",
    "context_gate_switch",
    "dependent_gate_switch",
)


@torch.no_grad()
def context_intervention(model, support, padding):
    weight = model.input_to_independent.weight
    if (
        weight.ndim != 2
        or len(weight) != padding + 1
        or not torch.isfinite(weight).all()
        or torch.count_nonzero(weight[padding])
    ):
        raise ValueError(
            "Expected finite real embeddings plus an exactly zero padding row"
        )
    support = torch.as_tensor(support, dtype=torch.long, device=weight.device)
    if (
        support.ndim != 2
        or support.shape[1] != 2
        or (support < 0).any()
        or (support > padding).any()
        or ((support != padding).sum(1) < 1).any()
    ):
        raise ValueError("Expected one or two real objects in two support slots")
    mu = weight[:padding].mean(dim=0)
    native_slots = model.get_independent_rep(support)
    neutral_slots = native_slots.clone()
    neutral_slots[support == padding] = mu
    native_input = native_slots.mean(dim=1)
    neutral_input = neutral_slots.mean(dim=1)
    native_pre = model.independent_to_context(native_input)
    neutral_pre = model.independent_to_context(neutral_input)
    native = model.get_context_rep(support)
    neutral = model.nonlinearity(neutral_pre)
    pair = (support != padding).all(1)
    if not torch.equal(native[pair], neutral[pair]):
        raise ValueError("Pair context changed")
    return dict(
        mu=mu,
        native_input=native_input,
        neutral_input=neutral_input,
        native_pre=native_pre,
        neutral_pre=neutral_pre,
        native_context=native,
        neutral_context=neutral,
    )


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


@torch.no_grad()
def item_intervention(model, items, names):
    if (
        not items["Argument 1-Premise 1"].equals(items["Argument 2-Premise 1"])
        or not items["Argument 1-Conclusion"].equals(items["Argument 2-Conclusion"])
        or items["Argument 1-Premise 2"].isna().any()
        or items["Argument 2-Premise 2"].notna().any()
    ):
        raise ValueError("Original same-query [a,b] versus [a,padding] items required")
    native = paired_trace(model, items, names)
    first, second = _paired_arguments(items)
    intervention = context_intervention(model, native["second"]["supports"], len(names))
    neutral = trace_arguments(model, second, names, intervention["neutral_context"])
    # Re-evaluate the unchanged pair through the same public scorer/graph.
    pair_after = trace_arguments(model, first, names)
    for key in ["logits", "context", "dependent", "query_hub"]:
        np.testing.assert_array_equal(native["first"][key], pair_after[key])
    np.testing.assert_array_equal(native["second"]["query_hub"], neutral["query_hub"])
    pair = native["first"]["logits"].astype(float)
    single = native["second"]["logits"].astype(float)
    changed = neutral["logits"].astype(float)
    frame = items.copy()
    (
        frame["pair_logit"],
        frame["native_singleton_logit"],
        frame["neutral_singleton_logit"],
    ) = (pair, single, changed)
    frame["native_margin"], frame["neutral_margin"] = single - pair, changed - pair
    frame["mean_shift_component"] = frame.native_margin - frame.neutral_margin
    np.testing.assert_allclose(
        frame.native_margin,
        frame.neutral_margin + frame.mean_shift_component,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        frame.mean_shift_component, single - changed, rtol=0, atol=1e-12
    )
    frame["native_preference"] = (frame.native_margin > 0).astype(float)
    frame["neutral_preference"] = (frame.neutral_margin > 0).astype(float)
    frame["ranking_changed"] = (
        frame.native_preference != frame.neutral_preference
    ).astype(float)
    frame["native_tie"], frame["neutral_tie"] = frame.native_margin.eq(
        0
    ), frame.neutral_margin.eq(0)
    frame["context_change_norm"] = np.linalg.norm(
        neutral["context"] - native["second"]["context"], axis=1
    )
    frame["dependent_change_norm"] = np.linalg.norm(
        neutral["dependent"] - native["second"]["dependent"], axis=1
    )
    frame["context_gate_switch"] = _numpy(
        (intervention["native_pre"].gt(0) != intervention["neutral_pre"].gt(0))
        .float()
        .mean(1)
    )
    frame["dependent_gate_switch"] = (
        (neutral["preactivation"] > 0) != (native["second"]["preactivation"] > 0)
    ).mean(1)
    arrays = {
        "mu": _numpy(intervention["mu"]),
        "singleton_supports": native["second"]["supports"],
        "pair_supports": native["first"]["supports"],
        "queries": native["second"]["queries"],
        "pair_logits_native": native["first"]["logits"],
        "pair_logits_neutral": pair_after["logits"],
        "pair_context_native": native["first"]["context"],
        "pair_context_neutral": pair_after["context"],
        "query_hub_native": native["second"]["query_hub"],
        "query_hub_neutral": neutral["query_hub"],
    }
    for name in ["native_input", "neutral_input", "native_pre", "neutral_pre"]:
        arrays[name] = _numpy(intervention[name])
    for prefix, trace in [("native", native["second"]), ("neutral", neutral)]:
        for key in [
            "context",
            "dependent",
            "preactivation",
            "logits",
            "query_projection",
        ]:
            arrays[f"singleton_{prefix}_{key}"] = trace[key]
    return frame, arrays


@torch.no_grad()
def probe_intervention(model, contexts, queries, padding):
    contexts, queries = np.asarray(contexts), np.asarray(queries)
    if not np.array_equal(queries, np.arange(padding)):
        raise ValueError("Frozen probe must query every real object in original order")
    native = probe_logits(model, contexts, queries)
    neutral = np.empty_like(native)
    norms, switches = [], []
    chunks = []
    query_hub = model.get_independent_rep(torch.from_numpy(queries).long()).clone()
    for start in range(0, len(contexts), 32):
        end = min(start + 32, len(contexts))
        intervention = context_intervention(model, contexts[start:end], padding)
        chunks.append(intervention)
        query = torch.from_numpy(queries).long()[None].repeat(end - start, 1)
        a, b = (
            intervention["native_context"],
            intervention["neutral_context"],
        )
        native_dep = model.get_context_dependent_rep(query, a)
        neutral_dep = model.get_context_dependent_rep(query, b)
        neutral[start:end] = _numpy(model.get_ft_output(query, b).squeeze(-1))
        norms.append(_numpy(torch.linalg.vector_norm(neutral_dep - native_dep, dim=-1)))
        switches.append(
            _numpy((native_dep.gt(0) != neutral_dep.gt(0)).float().mean(-1))
        )
    # Match the original probe's batch shape to avoid changing pair rounding.
    intervention = {
        key: chunks[0][key] if key == "mu" else torch.cat([c[key] for c in chunks])
        for key in chunks[0]
    }
    outside = (queries[None] != contexts[:, 0, None]) & (
        queries[None] != contexts[:, 1, None]
    )
    sizes = (contexts != padding).sum(1)
    pair = sizes == 2
    np.testing.assert_array_equal(native[pair], neutral[pair])
    if not torch.equal(
        query_hub, model.get_independent_rep(torch.from_numpy(queries).long())
    ):
        raise ValueError("Probe query embeddings changed")
    norm, switch = np.concatenate(norms), np.concatenate(switches)

    def average(values):
        return np.where(outside, values, 0).sum(1) / outside.sum(1)

    frame = pd.DataFrame(
        dict(
            support_id=np.arange(len(contexts)),
            support_size=sizes,
            out_of_support_queries=outside.sum(1),
            native_mean_logit=average(native.astype(float)),
            neutral_mean_logit=average(neutral.astype(float)),
            mean_logit_change=average(neutral.astype(float) - native.astype(float)),
            context_change_norm=_numpy(
                torch.linalg.vector_norm(
                    intervention["neutral_context"] - intervention["native_context"],
                    dim=-1,
                )
            ),
            dependent_change_norm=average(norm),
            context_gate_switch=_numpy(
                (intervention["native_pre"].gt(0) != intervention["neutral_pre"].gt(0))
                .float()
                .mean(-1)
            ),
            dependent_gate_switch=average(switch),
        )
    )
    summary = dict(
        singleton_supports=int((sizes == 1).sum()),
        pair_supports=int(pair.sum()),
        native_single_minus_pair=float(
            frame.loc[sizes == 1, "native_mean_logit"].mean()
            - frame.loc[pair, "native_mean_logit"].mean()
        ),
        neutral_single_minus_pair=float(
            frame.loc[sizes == 1, "neutral_mean_logit"].mean()
            - frame.loc[pair, "native_mean_logit"].mean()
        ),
    )
    arrays = dict(
        contexts=contexts,
        queries=queries,
        out_of_support=outside,
        native_logits=native,
        neutral_logits=neutral,
        dependent_change_norm=norm,
        dependent_gate_switch=switch,
        query_hub=_numpy(query_hub),
        **{k: _numpy(v) for k, v in intervention.items()},
    )
    return frame, arrays, summary


def _matrix(frame, metric):
    table = frame.pivot(index="seed", columns="item_id", values=metric).sort_index()
    if table.index.tolist() != [0, 1, 2, 3] or table.isna().any().any():
        raise ValueError("Complete paired seeds 0-3 and identical items required")
    return table


def summarize_items(frame, repetitions=2000):
    summary, paired, per_seed, matrices = [], [], [], {}
    for condition, group in frame.groupby("condition"):
        matrices[condition] = {m: _matrix(group, m) for m in METRICS}
        for metric in METRICS:
            summary.append(
                dict(
                    condition=condition,
                    metric=metric,
                    **mean_interval(matrices[condition][metric].values, repetitions),
                )
            )
        for neutral, native in [
            ("neutral_preference", "native_preference"),
            ("neutral_margin", "native_margin"),
        ]:
            paired.append(
                dict(
                    condition=condition,
                    metric=f"{neutral}_minus_native",
                    **mean_interval(
                        (
                            matrices[condition][neutral] - matrices[condition][native]
                        ).values,
                        repetitions,
                    ),
                )
            )
        for seed, rows in group.groupby("seed"):
            per_seed.append(
                dict(
                    condition=condition,
                    seed=seed,
                    **rows[list(METRICS)].mean().to_dict(),
                )
            )
    gaps = []
    a, b = matrices["released_reference"], matrices["human__human"]
    for key in METRICS:
        if not a[key].columns.equals(b[key].columns):
            raise ValueError("Condition item IDs differ")
    for kind in ["preference", "margin"]:
        native = a[f"native_{kind}"] - b[f"native_{kind}"]
        neutral = a[f"neutral_{kind}"] - b[f"neutral_{kind}"]
        for label, value in [
            (f"native_{kind}_gap", native),
            (f"neutral_{kind}_gap", neutral),
            (f"{kind}_gap_change", neutral - native),
        ]:
            gaps.append(
                dict(
                    metric=label,
                    contrast="released minus new human; change=neutral gap minus native gap",
                    **mean_interval(value.values, repetitions),
                )
            )
    return (
        pd.DataFrame(summary),
        pd.DataFrame(paired),
        pd.DataFrame(gaps),
        pd.DataFrame(per_seed),
    )


def frozen_snapshot():
    record = preservation_snapshot()
    for directory in [
        PREVIOUS,
        ROOT / "reports/semantic_retraining_encoder_diagnostics_20261103",
    ]:
        record.update(
            {
                str(p): sha256(p)
                for p in directory.rglob("*")
                if p.is_file() and p.name != ".run.lock"
            }
        )
    return record


def summarize_probes(frame, repetitions=2000):
    rows = []
    for condition, group in frame.groupby("condition"):
        single = group[group.support_size.eq(1)]
        pair = group[group.support_size.eq(2)]

        def values(data, metric):
            return _matrix(
                data.rename(columns={"support_id": "item_id"}), metric
            ).values

        a, b, p = (
            values(single, "native_mean_logit"),
            values(single, "neutral_mean_logit"),
            values(pair, "native_mean_logit"),
        )
        rng = np.random.default_rng(20261103)
        native_draws, neutral_draws = [], []
        for _ in range(repetitions):
            seeds = rng.integers(0, 4, size=4)
            si = rng.integers(0, a.shape[1], size=a.shape[1])
            pi = rng.integers(0, p.shape[1], size=p.shape[1])
            baseline = p[seeds[:, None], pi].mean()
            native_draws.append(a[seeds[:, None], si].mean() - baseline)
            neutral_draws.append(b[seeds[:, None], si].mean() - baseline)
        means = [
            float(a.mean() - p.mean()),
            float(b.mean() - p.mean()),
            float(b.mean() - a.mean()),
        ]
        for metric, mean, draws in zip(
            [
                "native_single_minus_pair",
                "neutral_single_minus_pair",
                "count_gap_change",
            ],
            means,
            [
                np.array(native_draws),
                np.array(neutral_draws),
                np.array(neutral_draws) - native_draws,
            ],
        ):
            rows.append(
                dict(
                    condition=condition,
                    metric=metric,
                    mean=mean,
                    ci_low=float(np.quantile(draws, 0.025)),
                    ci_high=float(np.quantile(draws, 0.975)),
                    seed_count=4,
                    singleton_supports=a.shape[1],
                    pair_supports=p.shape[1],
                    draws=repetitions,
                    method="Crossed seed bootstrap and separate singleton/pair support resampling; fixed out-of-support query population; paired intervention draws",
                )
            )
        for metric in [
            "mean_logit_change",
            "context_change_norm",
            "dependent_change_norm",
            "context_gate_switch",
            "dependent_gate_switch",
        ]:
            rows.append(
                dict(
                    condition=condition,
                    metric=f"singleton_{metric}",
                    **mean_interval(values(single, metric), repetitions),
                )
            )
    return pd.DataFrame(rows)


def verify_outputs(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("version") != VERSION or not manifest.get("complete"):
        raise ValueError("Completed mean-neutral experiment required")
    for name, h in manifest["outputs"].items():
        if sha256(directory / name) != h:
            raise ValueError(f"Mean-neutral output changed: {name}")
    for name, h in manifest["sources"].items():
        if sha256(Path(name)) != h:
            raise ValueError(f"Mean-neutral source changed: {name}")
    if frozen_snapshot() != json.loads(
        (directory / "preservation_initial.json").read_text()
    ):
        raise ValueError("A prior scientific artifact changed")
    verify_original_sources()
    return manifest


def run(output=DEFAULT_OUTPUT):
    torch.set_num_threads(1)
    output = Path(output)
    validate_output_directory(output)
    if (
        output.exists()
        and any(output.iterdir())
        and not (output / "protocol.json").exists()
    ):
        raise ValueError(
            "Use a new output directory; do not overwrite an earlier experiment"
        )
    if (output / "manifest.json").exists():
        return verify_outputs(output)
    verify_original_sources()
    with run_lock(output):
        snapshot = frozen_snapshot()
        old_snapshot = output / "preservation_initial.json"
        if old_snapshot.exists() and json.loads(old_snapshot.read_text()) != snapshot:
            raise ValueError("Earlier scientific artifacts changed")
        atomic_json(old_snapshot, snapshot)
        probe_path = STUDY / "representations/evaluation_queries.npz"
        with np.load(probe_path) as saved:
            contexts, queries = saved["contexts"], saved["query_objects"]
        if contexts.shape != (1317, 2) or queries.shape != (293,):
            raise ValueError("Original frozen probes changed")
        protocol = dict(
            version=VERSION,
            conditions=list(CONDITIONS),
            seeds=[0, 1, 2, 3],
            intervention="Replace zero slot only in singleton context-inference input with within-model mean of293 real embeddings. Stored embeddings, query path, pairs and weights unchanged.",
            choice="Original strict singleton-minus-pair raw margin >0, not LCA or calibrated probability.",
            warning="OOD mechanistic intervention; no architecture/training recommendation or unique causal percentage.",
            bootstrap="2000 crossed item/seed draws, seed20261103; paired intervention and condition differences. Hidden coordinates never averaged across models.",
            probe="All1317 frozen supports/all293 queries; summarize out-of-support query scalars. No invented argument pairs or probe preference benchmark.",
            source_probe_sha256=sha256(probe_path),
        )
        if (output / "protocol.json").exists() and json.loads(
            (output / "protocol.json").read_text()
        ) != protocol:
            raise ValueError("Protocol changed")
        atomic_json(output / "protocol.json", protocol)
        sources = {
            str(p): sha256(p)
            for p in [
                Path(__file__),
                ROOT / "run_isc_mean_neutral_padding.py",
                probe_path,
                ROOT / "iscci_validation/modeling.py",
                ROOT / "iscci_validation/simulations.py",
                ROOT / "iscci_validation/behavior.py",
                ROOT / "semantic_retraining/encoder_diagnostics.py",
                ROOT / "semantic_retraining/encoder_report.py",
                ROOT / "semantic_retraining/encoder_count_probe.py",
            ]
        }
        observations = load_tasks(DATA)["nonmonotonicity"]
        items, _ = item_table("nonmonotonicity", observations)
        if len(items) != 80:
            raise ValueError("Original80 items required")
        frames, probes, checks = [], [], []
        (output / "per_model").mkdir(exist_ok=True)
        for condition in CONDITIONS:
            for seed in range(4):
                print(f"Mean-neutral: {condition} seed {seed}", flush=True)
                model, names, path = load_reference(condition, seed)
                if len(names) != 293 or model.input_to_independent.weight.shape != (
                    294,
                    64,
                ):
                    raise ValueError("Expected original293/64 embedding inventory")
                sources[str(path)] = sha256(path)
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                frame, arrays = item_intervention(model, items, names)
                first, second = _paired_arguments(items)
                scorer_pair, scorer_single = score_arguments(
                    model, first, names
                ), score_arguments(model, second, names)
                native_error = max(
                    np.max(np.abs(scorer_pair - frame.pair_logit)),
                    np.max(np.abs(scorer_single - frame.native_singleton_logit)),
                )
                old_path = PREVIOUS / "trace" / f"{condition}_seed_{seed}.csv"
                sources[str(old_path)] = sha256(old_path)
                old = pd.read_csv(old_path).set_index("item_id").reindex(frame.item_id)
                if old.isna()["prediction"].any():
                    raise ValueError("Saved native item IDs mismatch")
                saved_error = float(
                    np.max(np.abs(old.prediction.values - frame.native_margin))
                )
                if max(native_error, saved_error) > 1e-5 or not np.array_equal(
                    old.model_choice.values, frame.native_preference.values.astype(bool)
                ):
                    raise ValueError("Native saved/scorer parity failed")
                frame["condition"], frame["seed"], frame["checkpoint_sha256"] = (
                    condition,
                    seed,
                    sources[str(path)],
                )
                directory = output / "per_model" / f"{condition}_seed_{seed}"
                directory.mkdir(exist_ok=True)
                frame.to_csv(directory / "items.csv", index=False)
                np.savez_compressed(directory / "item_traces.npz", **arrays)
                probe, probe_arrays, probe_summary = probe_intervention(
                    model, contexts, queries, len(names)
                )
                probe["condition"], probe["seed"] = condition, seed
                probe.to_csv(directory / "probe_supports.csv", index=False)
                np.savez_compressed(directory / "probe_traces.npz", **probe_arrays)
                if sha256(path) != sources[str(path)] or any(
                    not torch.equal(v, state[k]) for k, v in model.state_dict().items()
                ):
                    raise ValueError("Checkpoint or model weights changed")
                check = dict(
                    condition=condition,
                    seed=seed,
                    native_scorer_max_error=float(native_error),
                    native_saved_max_error=saved_error,
                    native_choices_identical=True,
                    weights_unchanged=True,
                    checkpoint_sha256=sources[str(path)],
                    pair_scores_identical=True,
                    query_embeddings_identical=True,
                    decomposition_max_error=float(
                        np.max(
                            np.abs(
                                frame.native_margin
                                - frame.neutral_margin
                                - frame.mean_shift_component
                            )
                        )
                    ),
                    **probe_summary,
                )
                atomic_json(directory / "checks.json", check)
                frames.append(frame)
                probes.append(probe)
                checks.append(check)
        frame = pd.concat(frames, ignore_index=True)
        frame.to_csv(output / "item_predictions.csv", index=False)
        all_probes = pd.concat(probes, ignore_index=True)
        all_probes.to_csv(output / "probe_support_predictions.csv.gz", index=False)
        summarize_probes(all_probes).to_csv(output / "probe_summary.csv", index=False)
        pd.DataFrame(checks).to_csv(output / "integrity_checks.csv", index=False)
        for name, table in zip(
            [
                "condition_summary",
                "paired_intervention_effects",
                "released_human_gaps",
                "per_seed",
            ],
            summarize_items(frame),
        ):
            table.to_csv(output / f"{name}.csv", index=False)
        if frozen_snapshot() != snapshot:
            raise ValueError("An earlier scientific artifact changed")
        manifest = dict(
            version=VERSION,
            complete=True,
            models=24,
            items_per_model=80,
            probe_supports_per_model=1317,
            prior_files_unchanged=len(snapshot),
            sources=sources,
            outputs={
                str(p.relative_to(output)): sha256(p)
                for p in output.rglob("*")
                if p.is_file() and p.name not in ["manifest.json", ".run.lock"]
            },
        )
        atomic_json(output / "manifest.json", manifest)
        return manifest


def report(output=DEFAULT_OUTPUT, destination=DEFAULT_REPORT):
    output, destination = Path(output), Path(destination)
    manifest = verify_outputs(output)
    validate_output_directory(destination)
    if destination.exists() and any(destination.iterdir()):
        previous = destination / "manifest.json"
        if (
            not previous.exists()
            or json.loads(previous.read_text()).get("version") != VERSION
        ):
            raise ValueError("Do not overwrite an unrelated report")
    destination.mkdir(parents=True, exist_ok=True)
    data = destination / "source_data"
    data.mkdir(exist_ok=True)
    summary = pd.read_csv(output / "condition_summary.csv")
    gaps = pd.read_csv(output / "released_human_gaps.csv")
    probe = pd.read_csv(output / "probe_summary.csv")
    items = pd.read_csv(output / "item_predictions.csv")
    table = summary.pivot(index="condition", columns="metric", values="mean").reindex(
        CONDITIONS
    )
    table.to_csv(data / "condition_means.csv")
    wide = summary.pivot(
        index="condition", columns="metric", values=["mean", "ci_low", "ci_high"]
    ).reindex(CONDITIONS)
    wide.columns = [f"{metric}_{statistic}" for statistic, metric in wide.columns]
    wide.to_csv(data / "condition_summary_with_intervals.csv")
    for name in [
        "condition_summary",
        "released_human_gaps",
        "probe_summary",
        "paired_intervention_effects",
        "per_seed",
        "integrity_checks",
    ]:
        pd.read_csv(output / f"{name}.csv").to_csv(data / f"{name}.csv", index=False)
    from .human_reporting import descriptive_table
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = {"native": "#187e91", "neutral": "#b54862", "component": "#a57b15"}
    labels = [LABELS[c] for c in CONDITIONS]

    def points(ax, metric, offset, color, label):
        d = (
            summary[summary.metric.eq(metric)]
            .set_index("condition")
            .reindex(CONDITIONS)
        )
        x = np.arange(len(CONDITIONS)) + offset
        ax.vlines(x, d.ci_low, d.ci_high, color=color, linewidth=1.3)
        ax.plot(x, d["mean"], "o", color=color, label=label, markersize=4)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    for ax, base, title in [
        (axes[0, 0], "preference", "Argument-2 preference"),
        (axes[0, 1], "margin", "Singleton-minus-pair raw margin"),
    ]:
        for mode, offset in [("native", -0.12), ("neutral", 0.12)]:
            points(ax, f"{mode}_{base}", offset, colors[mode], mode)
        ax.set(title=title, xticks=range(6), xticklabels=labels)
        ax.tick_params(axis="x", rotation=25)
        ax.legend()
        if base == "preference":
            ax.set_ylim(-0.03, 1.03)
        else:
            ax.axhline(0, color="#888888", linewidth=0.8)
    points(axes[1, 0], "ranking_changed", 0, "#555555", "Changed native choice")
    axes[1, 0].set(
        title="Fraction of item choices changed",
        xticks=range(6),
        xticklabels=labels,
        ylim=(-0.03, 1.03),
    )
    axes[1, 0].tick_params(axis="x", rotation=25)
    g = gaps.set_index("metric")
    ax = axes[1, 1]
    for i, key in enumerate(
        ["native_preference_gap", "neutral_preference_gap", "preference_gap_change"]
    ):
        r = g.loc[key]
        ax.hlines(i, r.ci_low, r.ci_high, color="#333333")
        ax.plot(r["mean"], i, "o", color="#187e91")
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["Native gap", "Mean-neutral gap", "Paired gap change"],
        xlabel="Released minus new-human preference; change = neutral - native",
        title="Paired gaps, 95% item/seed intervals",
    )
    ax.invert_yaxis()
    fig.suptitle("Mean-neutral padding | context-path-only OOD intervention")
    figures = ["figure_1_native_neutral_comparison", "figure_2_margin_decomposition"]
    save_figure(fig, figures[0], destination / "figures")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for metric, offset, color, label in [
        ("native_margin", -0.23, colors["native"], "Native margin"),
        ("neutral_margin", 0, colors["neutral"], "Neutral margin"),
        ("mean_shift_component", 0.23, colors["component"], "Mean-shift component"),
    ]:
        points(axes[0], metric, offset, color, label)
    axes[0].set(
        title="Native = neutral + mean-shift component",
        ylabel="Mean raw logit difference",
        xticks=range(6),
        xticklabels=labels,
    )
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].axhline(0, color="#888888", linewidth=0.8)
    axes[0].legend(fontsize=8)
    for condition, color in [
        ("released_reference", colors["native"]),
        ("human__human", colors["neutral"]),
    ]:
        group = items[items.condition.eq(condition)]
        axes[1].scatter(
            group.neutral_margin,
            group.mean_shift_component,
            s=9,
            alpha=0.4,
            color=color,
            label=LABELS[condition],
        )
    limits = [float(items.neutral_margin.min()), float(items.neutral_margin.max())]
    axes[1].plot(
        limits, [-v for v in limits], "--", color="#777777", label="Native margin = 0"
    )
    axes[1].set(
        xlabel="Neutral margin (seed-item scalar)",
        ylabel="Mean-shift component (seed-item scalar)",
        title="Conditional-path decomposition, not causal percentages",
    )
    axes[1].legend(fontsize=8)
    fig.suptitle("Margin decomposition | shared pair and query, unchanged weights")
    save_figure(fig, figures[1], destination / "figures")
    indexed = summary.set_index(["condition", "metric"])

    def value(condition, metric):
        row = indexed.loc[(condition, metric)]
        return f"{row['mean']:.4f} [{row.ci_low:.4f}, {row.ci_high:.4f}]"

    lines = [
        "# Mean-Neutral Padding Results",
        "",
        "Completed: 6 conditions x 4 existing checkpoints x 80 original items. No retraining or new labels.",
        "",
        "## Primary Results",
        "",
        "Values are mean [paired 95% item/seed percentile interval], 2,000 crossed draws. Native and intervened observations share every resampled seed and item. Strict margin >0 is the original choice rule; ties remain False.",
        "",
        "| Condition | Native preference | Neutral preference | Native margin | Neutral margin | Mean-shift component | Choices changed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for condition in CONDITIONS:
        lines.append(
            "| "
            + " | ".join(
                [LABELS[condition], *[value(condition, m) for m in METRICS[:6]]]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Released Versus New Human",
            "",
            descriptive_table(gaps, ["metric", "mean", "ci_low", "ci_high"]),
            "",
            f"The signed native preference gap is {g.loc['native_preference_gap','mean']:.4f}; after mean-neutral padding it is {g.loc['neutral_preference_gap','mean']:.4f}. The paired gap change is {g.loc['preference_gap_change','mean']:.4f} [{g.loc['preference_gap_change','ci_low']:.4f}, {g.loc['preference_gap_change','ci_high']:.4f}]. Compare the signed and absolute remaining gaps; an interval including zero is not evidence of equivalence.",
            "",
            "## Context and Integration",
            "",
            "Changes below compare native versus mean-neutral singleton computation within each network. Context gate-switch rates use the affine context preactivation >0; dependent gate-switch rates use the query/context integration preactivation >0. Norms are within-model L2 distances, not aligned coordinates across networks.",
            "",
            "| Condition | Context L2 change | Dependent L2 change | Context gates switched | Dependent gates switched |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for condition in CONDITIONS:
        lines.append(
            "| "
            + " | ".join(
                [LABELS[condition], *[value(condition, m) for m in METRICS[6:]]]
            )
            + " |"
        )
    p = probe[
        probe.metric.isin(
            [
                "native_single_minus_pair",
                "neutral_single_minus_pair",
                "count_gap_change",
            ]
        )
    ]
    lines.extend(
        [
            "",
            "## Separate Nonhuman Probe",
            "",
            "The frozen set contains 293 singleton supports and 1,024 pair supports. All 293 real query objects are saved; summaries exclude a query appearing in its support. There are no invented paired arguments, human responses or argument-2 preference rates for this set. Query population is held fixed, while uncertainty jointly resamples seeds and separately resamples singleton/pair support rows. Intervened and native draws are paired. Additional singleton norms and gate intervals are in probe_summary.csv.",
            "",
            descriptive_table(p, ["condition", "metric", "mean", "ci_low", "ci_high"]),
            "",
            "## Interpretation and Limits",
            "",
            "This is an out-of-distribution intervention, not evidence that mean-neutral padding is a better architecture or better native human predictor. Each model uses only its own mean of all 293 real embeddings, excluding the zero row. No human outcomes fit the mean or select settings.",
            "",
            "The neutral comparison removes the common mean increment from the singleton-versus-pair context input: x_single* - x_pair = -(h(b)-mu)/2. Any remaining item margin therefore reflects that residual content contrast passing through the model's learned nonlinear context inference and query-dependent integration/readout. The common query and both sets of learned biases still shape the gates. A residual difference does not uniquely locate a cause in the encoder versus downstream weights, prove information loss, or establish which historical training modification mattered.",
            "",
            "Native margin = neutral margin + mean-shift component is an exact conditional-path identity. Nonlinear interactions are allocated by this chosen intervention path; neither term is a unique causal percentage. Preference is a thresholded ordering, not accuracy or a calibrated probability. Seed intervals reflect four existing downstream fits; released/reconstructed conditions share a semantic table, while new conditions include independent semantic seeds.",
            "",
            "## Integrity and Reproduction",
            "",
            f"All {manifest['models']} checkpoint file hashes and in-memory parameter tensors were unchanged. Pair logits/contexts and query embeddings were unchanged. Original scorer and saved item-level choices replayed, with numeric tolerance 1e-5 for saved text/floating-point parity; decomposition tolerance is 1e-12. Full errors are in integrity_checks.csv. {manifest['prior_files_unchanged']} earlier scientific artifact files were hash-verified unchanged. No LCA parameters, scoring thresholds, configurations or historical results changed.",
            "",
            "```bash",
            "python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py",
            "python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py --report-only",
            "python -m pytest -q ISC-CI_LLM_validation/tests/test_mean_neutral_padding.py",
            "```",
            "",
            f"Artifacts: `{output}`. `item_predictions.csv` contains all 1,920 seed/item predictions, margins, choices and mechanism scalars. `per_model/*/item_traces.npz` retains within-model numeric paths and mu. `probe_support_predictions.csv.gz` contains all 31,608 support/seed rows; `per_model/*/probe_traces.npz` saves every native/neutral query logit and exclusion mask. Summary/paired-effect/gap tables and source hashes are included. Figures are SVG/PDF/300-dpi PNG with source tables.",
            "",
            "No additional experiments are launched by this command or recommended automatically.",
        ]
    )
    (destination / "MEAN_NEUTRAL_PADDING_RESULTS.md").write_text(
        "\n".join(lines) + "\n"
    )
    result = dict(
        version=VERSION,
        complete=True,
        figures=figures,
        artifact_manifest_sha256=sha256(output / "manifest.json"),
        outputs={
            str(p.relative_to(destination)): sha256(p)
            for p in destination.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        },
    )
    atomic_json(destination / "manifest.json", result)
    return result
