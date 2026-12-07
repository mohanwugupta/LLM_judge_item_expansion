"""Read saved ISC remediation results; never fit or select models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .encoder_report import mean_interval
from .inventory import sha256
from .isc_remediation import output, verify_inputs, load_config
from .isc_paper import ROOT, SOURCE, OUTPUT as PAPER, BASE, load_base
from .provenance import atomic_json


def triplet_statistics(frame):
    rows = []
    for (group, variant), subset in frame[frame.seed >= 0].groupby(
        ["group", "variant"]
    ):
        if subset.duplicated(["seed", "item"]).any():
            raise ValueError("Duplicate seed/item predictions")
        matrix = subset.pivot(index="seed", columns="item", values="correct")
        rows.append(
            dict(
                group=group,
                variant=int(variant),
                **mean_interval(matrix.values, repetitions=2000, seed=20261122),
            )
        )
    return pd.DataFrame(rows)


def mapping_integrity(variants, trials):
    rows = []
    for variant, record in variants.items():
        reverse = {}
        for name, index in record["indices"].items():
            reverse.setdefault(index, []).append(name)
        collisions = [sorted(names) for names in reverse.values() if len(names) > 1]
        collapsed = sum(
            len({record["indices"][row[k]] for k in ["head", "O1", "O2"]}) < 3
            for _, row in trials.iterrows()
        )
        rows.append(
            dict(
                variant=int(variant),
                one_to_one=not collisions,
                colliding_names=collisions,
                collapsed_trials=int(collapsed),
            )
        )
    return rows


def validate_jobs(records):
    expected = {("comparison", "matched_bias", s) for s in range(10)}
    expected |= {
        (k, g, s)
        for k in ["blocked", "interleaved", "behavior"]
        for g in ["released", "fresh"]
        for s in range(10)
    }
    keys = [(r["kind"], r["group"], r["seed"]) for r in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or duplicated remediation jobs")
    for row in records:
        if row["kind"] == "comparison":
            if row["epochs"] != 30 or row["biases"] is not True:
                raise ValueError("Unmatched comparison recipe")
        elif (
            not row["frozen_parameters_unchanged"]
            or row["size_initialization_error"] > 1e-6
            or row["trainable_parameters"] != (80 if row["kind"] == "behavior" else 32)
        ):
            raise ValueError("Failed task-only integrity checks")


def require_practical_review(folder=None):
    folder = output() if folder is None else Path(folder)
    review = json.loads((folder / "practical_review.json").read_text())
    if not review.get("review_complete") or not review.get(
        "ready_for_scoped_native_feature_space_comparisons"
    ):
        raise ValueError("Scoped ISC replication review is incomplete")
    for name, expected in review["sources"].items():
        if sha256(Path(name)) != expected:
            raise ValueError(f"Scoped ISC review source changed: {name}")
    if folder.resolve() != output().resolve():
        raise ValueError("Unknown scoped ISC review namespace")
    verify_inputs()
    records = json.loads((folder / "model_summary.json").read_text())
    validate_jobs(records)
    for row in records:
        directory = (
            folder / "models" / row["kind"] / row["group"] / f"seed_{row['seed']}"
        )
        for name, expected in row["outputs"].items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Scoped ISC review model changed: {directory / name}")
    return review


def report():
    verify_inputs()
    folder = output()
    records = json.loads((folder / "model_summary.json").read_text())
    validate_jobs(records)
    for row in records:
        directory = (
            folder / "models" / row["kind"] / row["group"] / f"seed_{row['seed']}"
        )
        for name, expected in row["outputs"].items():
            if sha256(directory / name) != expected:
                raise ValueError(
                    f"Changed remediation model output: {directory / name}"
                )
    frame = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k not in ["outputs", "training_fit"]}
            | r["training_fit"]
            for r in records
        ]
    )
    frame.to_csv(folder / "training_summary.csv", index=False)
    trials = pd.read_csv(folder / "triplet_item_predictions.csv.gz")
    mapping_audit = mapping_integrity(
        json.loads((folder / "mapping_variants.json").read_text()),
        pd.read_csv(SOURCE / "data/leuven_triplets_meanagree.csv"),
    )
    atomic_json(folder / "mapping_identity_audit.json", mapping_audit)
    if any(r["collapsed_trials"] for r in mapping_audit):
        raise ValueError("Crosswalk collapses distinct stimuli within a trial")
    triplets = triplet_statistics(trials)
    triplets.to_csv(folder / "triplet_intervals.csv", index=False)
    by_type = (
        trials[trials.seed >= 0]
        .groupby(["group", "variant", "type"])
        .correct.mean()
        .unstack()
    )
    by_type.to_csv(folder / "triplet_agreement_by_type.csv")
    controls = (
        frame[frame.kind.isin(["blocked", "interleaved"])]
        .groupby(["kind", "group"])[
            ["within_start", "within_end", "across_start", "across_end"]
        ]
        .mean()
    )
    controls.to_csv(folder / "task_only_geometry_summary.csv")
    behavior = (
        frame[frame.kind == "behavior"]
        .groupby("group")
        .agg(
            mean_size_mae=("size_mae", "mean"),
            min_size_mae=("size_mae", "min"),
            max_size_mae=("size_mae", "max"),
            converged=("criterion_reached", "sum"),
            mean_epochs=("epochs", "mean"),
        )
    )
    behavior.to_csv(folder / "task_only_behavior_summary.csv")
    item_frames = []
    for row in records:
        if row["kind"] != "behavior":
            continue
        directory = folder / "models/behavior" / row["group"] / f"seed_{row['seed']}"
        item_frames.append(
            pd.read_csv(directory / "item_predictions.csv").assign(
                group=row["group"], seed=row["seed"]
            )
        )
    items = pd.concat(item_frames, ignore_index=True)
    items.to_csv(folder / "task_only_behavior_item_predictions.csv.gz", index=False)
    effects = items.groupby(["group", "block_type", "size_condition", "cat_condition"])[
        ["size_mae", "error"]
    ].mean()
    effects.to_csv(folder / "task_only_behavior_cells.csv")
    comparison = frame[frame.kind == "comparison"]
    comparison_summary = comparison[
        ["within", "across", "directional_p", "bce", "positive_recall"]
    ].mean()
    comparison_summary.to_csv(
        folder / "matched_comparison_summary.csv", header=["mean"]
    )
    context_rows = []
    for group in ["released", "fresh"]:
        base = load_base(group, 0)
        with torch.no_grad():
            layer = base.context_input_to_task_context_rep_weights
            activity = torch.sigmoid(layer.weight[:, 33] + layer.bias)
        context_rows.append(
            dict(
                group=group,
                minimum=float(activity.min()),
                maximum=float(activity.max()),
                mean_sigmoid_derivative=float((activity * (1 - activity)).mean()),
            )
        )
    context_stats = pd.DataFrame(context_rows)
    context_stats.to_csv(
        folder / "size_context_initialization_statistics.csv", index=False
    )
    core = json.loads((BASE / "replication.json").read_text())
    parity = pd.read_csv(PAPER / "notebook_statistic_parity.csv")
    full_gate = json.loads((PAPER / "full_replication_gate.json").read_text())
    decision = dict(
        review_complete=True,
        ready_for_scoped_native_feature_space_comparisons=bool(
            core["passed"] and parity.passed.all()
        ),
        full_paper_replicated=False,
        all_paper_behavioral_claims_supported=False,
        basis="Investigator-authorized practical judgment after reviewing results, not preregistered equivalence",
        scope="Original ISC native recipe and core representation comparisons; no claim of successful repaired-control or exact paper behavioral regeneration",
        unresolved=[
            "Triplet saved-result and paper mismatch even for released checkpoints",
            "Complement null not reproduced by matched-bias fixed30 training",
            "Frozen task-only control does not reproduce literal full-network relearning",
            "Historical noise/MDS/backend provenance remains incomplete",
        ],
        new_jobs=len(records),
        old_full_gate_unchanged_false=not full_gate["passed"],
        sources={
            str(p): sha256(p)
            for p in [
                folder / "protocol.json",
                folder / "model_summary.json",
                BASE / "replication.json",
                PAPER / "full_replication_gate.json",
                Path(__file__),
                folder / "triplet_item_predictions.csv.gz",
                ROOT.parent
                / "docs/iscci_semantic_retraining/ISC_DISCREPANCY_LEDGER.md",
            ]
        },
        alternative_training_automatically_launched=False,
    )
    if not decision["ready_for_scoped_native_feature_space_comparisons"]:
        raise ValueError("Core reference or source-data reanalysis failed")
    atomic_json(folder / "practical_review.json", decision)
    core_table = pd.DataFrame(
        {
            g: {
                "Independent RSA": core[g]["independent_r"],
                "Dependent RSA": core[g]["dependent_r"],
            }
            for g in ["released", "fresh"]
        }
    )
    text = f"""# ISC Practical Remediation v2

ISC only. This is a practical, scoped judgment authorized on2026-11-22, not a
retroactive preregistration or full-paper equivalence declaration. Prior source
replay artifacts/checkpoints remain unchanged. No alternative-feature fits or
ISC-CI fits were launched in this phase. Seventy reference-only repair fits.

## Decision

Ready for native feature-space/core-geometry comparisons, with the limitations
below carried forward. NOT ready to claim all original behavioral/control
experiments replicate. The old full-paper gate remains false. Use both released
and freshly retrained350-object references; the293-object adapted human condition
is not an exact-original reference. No parameter/epoch/mapping selection used
human agreement. Small core differences are compatible with unknown historical
RNG/backend; the larger mismatches are not dismissed as seed noise.

## Main Reference

{core_table.to_markdown(floatfmt='.6f')}

All72provided-table ANOVA values reproduce within5e-7. That is source-data
reanalysis, not fresh generation of the unavailable71-run noisy simulation.

## Full Triplet Reconstruction

All234items scored by cosine similarity in context-independent hubs (paper
pp35-38), independently for ten released and ten fresh networks. Seed-1 rows
are ensemble-mean RDM predictions, not extra independent models. Hidden-unit
coordinates are never aligned or averaged.

{triplets[['group','variant','mean','ci_low','ci_high','seed_count','items']].to_markdown(index=False, floatfmt='.5f')}

Intervals reuse the crossed item/seed percentile bootstrap. Variants are four
exhaustive prybar/sweatshirt mappings, NOT independent observations and never
pooled to inflate sample size. Several other qualifier mappings are explicit
assumptions. Similar accuracy across variants does not verify author identities.
Only variant3 maps each distinct requested name to a distinct source object:
prybar=crowbar2 and sweat shirt=sweater2, retaining automatic crowbar/sweater
matches. Variants0-2 allow cross-name identity collisions, but none collapses
stimuli within a trial. Variant3 is structurally preferred, not selected for
accuracy; all four remain sensitivity results. See `mapping_identity_audit.json`.
Paper178/234=.7607; saved source170/234=.7265; human majority agreement.7447.
The released checkpoint reconstruction itself misses the archived result, so this
is not uniquely a fresh-training failure. Do not claim near-human triplet validity.

## Matched Comparison Control

Biases=True (matching main), literal complement targets,30epochs,ten seeds.

{comparison_summary.to_frame('mean').to_markdown(floatfmt='.6f')}

Historical released within/across=.5942/.6572; literal fresh30 with biases=False
=.1816/.3674; declared10=.9524/.9520 but underfit. Bias matching removes a real
confound, not the remaining geometry/null mismatch. Do not substitute the
underfit10epoch null or tune the epoch budget to the desired effect.

## Corrected Task-only Control

Original size column33 and entire16D bias transferred; all pretrained weights
bitwise fixed. Only16control weights per cue learned:32A5,80E3. Sigmoid bounded
task-context parameterization retained from the released implementation. Task
seeds vary learning order; these fits use each group's base0, not ten pretrained
base seeds. Split-half metric does not consume training RNG. Actual epochs0..5.

{controls.to_markdown(floatfmt='.6f')}

{behavior.to_markdown(floatfmt='.6f')}

Nonconverged rows are retained, never mislabeled as reaching.18. E3 uses source
.975distractor and size-output MAE; A5 uses source full-strength blended inputs.
Literal replay changes non-task weights; the repaired task-only run does NOT
reproduce that learning or establish the manuscript mechanism. Freezing, transfer
and RNG fixes co-occur, so this comparison does not identify a unique causal
contribution of any one repair. Apparent source learning cannot be attributed
solely to control adjustment.
No learning-rate, strength, epoch or noise search followed these results.

Static source size-context statistics for the two actual initialization bases:

{context_stats.to_markdown(index=False, floatfmt='.7f')}

Near-saturated sigmoid activity limits local gradients when adjusting pre-sigmoid
cue weights. The fixed direct hub-output path also cannot be reconfigured by
task-only learning. These are plausible computational constraints, not proof of
a unique cause: we did not substitute direct unbounded activity optimization or
run a new causal ablation. Mean derivatives are within-network scalar summaries,
not coordinate alignment across networks.

## Remaining Limits and Reproduction

See `docs/iscci_semantic_retraining/ISC_DISCREPANCY_LEDGER.md` for every action
and exclusion. Historical initializations, exact noisy71-run recipe, renamed
author crosswalk and some plotting/MDS choices cannot be recovered from available
public evidence. Manuscript3vs13category/fixed-bias/stopping descriptions also
differ from the released primary recipe. Labels and external human tests stay
frozen. Full V4 ensembles remain deferred.

```sh
export PYTHONPATH=ISC-CI_LLM_validation:$PYTHONPATH
python -m semantic_retraining.isc_remediation --stage all --workers 4
python -m semantic_retraining.isc_remediation_report
```

After explicitly accepting these limits, subsequent native feature-space
training can use `run_semantic_retraining.py --accept-documented-isc-limitations
--stage train --allow-unreviewed`. This opt-in verifies the scoped review and
repair hashes. Without it, the default full-paper guard remains strict. No such
alternative training was invoked by this report.

Completed fits are reused only after protocol/output hash checks. Package/backend
details and final integrity evidence are recorded in `final_verification.json`.
"""
    (folder / "ISC_PRACTICAL_REPLICATION_RESULTS.md").write_text(text)
    return decision


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
