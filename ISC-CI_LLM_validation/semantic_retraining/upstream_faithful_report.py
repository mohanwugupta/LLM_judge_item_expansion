"""Saved-data-only report for literal original ISC and separately adapted models."""

import json
from pathlib import Path
import pandas as pd

from .upstream_faithful import ROOT, VERSION, snapshot, check_sources
from .inventory import sha256
from .provenance import atomic_json, validate_output_directory
from .human_reporting import descriptive_table


def report(config):
    output, destination = (
        ROOT / config["output_directory"],
        ROOT / config["report_directory"],
    )
    validate_output_directory(destination)
    check_sources(output)
    previous = json.loads((output / "preservation_initial.json").read_text())
    if snapshot() != previous:
        raise ValueError("Earlier scientific artifacts changed")
    destination.mkdir(parents=True, exist_ok=True)
    rsa = (
        json.loads((output / "gates/rsa.json").read_text())
        if (output / "gates/rsa.json").exists()
        else {}
    )
    reference = (
        json.loads((output / "gates/reference.json").read_text())
        if (output / "gates/reference.json").exists()
        else {}
    )
    lines = [
        "# Upstream-Faithful ISC -> ISC-CI Reconstruction",
        "",
        f"Version: `{VERSION}`. Original core-RSA gate: **{rsa.get('passed','not run')}**. Fresh-encoder downstream gate: **{reference.get('passed','not run')}**.",
        "",
        "## Original ISC Replication",
        "",
        "Ten independently initialized semantic fits execute the unedited original ISCModel constructor/train method, BCEWithLogitsLoss and Adam optimizer, using the unedited Leuven loader. Original settings: 350 objects, 2,541 semantic +355 auxiliary outputs, 33 semantic +3 auxiliary tasks, hidden biases enabled, Adam .05, batch64, 30epochs. All seeds0-9 are included; no seed or setting is selected by outcome. Historical last-ID dropping and its1,532 zero-target rows are retained in this reference only. Completion is fixed-budget, not a claim of strict convergence.",
        "",
    ]
    if rsa:
        rows = []
        for kind, name in [("released", "Released ten"), ("fresh", "Fresh native ten")]:
            d = rsa[kind]
            rows.append(
                dict(
                    condition=name,
                    independent_r=d["independent_r"],
                    dependent_r=d["dependent_r"],
                    directional_p=d["original_directional_p"],
                )
            )
        lines.extend(
            [
                descriptive_table(
                    pd.DataFrame(rows),
                    ["condition", "independent_r", "dependent_r", "directional_p"],
                ),
                "",
                "Both ensembles use the unedited original Analysis2 code and10,000 bootstrap draws, including its historical filtering/padded-index sampling. Frozen absolute tolerance is .05 for both RSA statistics; it is not an equivalence test. Original p=0 means zero events in the bootstrap, not a literal zero probability.",
                "",
            ]
        )
    lines.extend(
        [
            "## Fresh ISC -> Fresh ISC-CI",
            "",
            "This reference does not initialize from the released pretrained hub table. Each fresh350-object ISC checkpoint supplies its own sigmoid hubs. The released table was used only to recover the fixed293-row source-index mapping, including legacy source-row reuse. Those same fixed indices select rows from each fresh encoder; no nearest-neighbor mapping is fitted to retrained coordinates. This numeric provenance is not approval of semantic aliases or additional auxiliary metadata.",
            "",
            "All four downstream seeds0-3 share ONE freshly trained original semantic model0, matching the released checkpoint hierarchy. They use the unchanged original human385-context matrix, frozen transferred embeddings, a literal zero padding row, native support averaging/scoring, Adam .001, task-loss weight .5, 400epochs,1024episodes/epoch and batch128. Mean-neutral padding is NOT used. The public original ISC-CI launcher is missing; the reconstructed loop is checked against unedited native graph/loss/optimizer updates.",
            "",
            "Original human stimuli, observations, queries, grouped CV, scoring and2,000-draw item/seed uncertainty are unchanged. Released deterministic notebook statistics use numerical fidelity; independently retrained original encoders use the previously frozen released-seed statistical replication envelope. Neither criterion is widened for these results.",
            "",
        ]
    )
    if reference:
        lines.extend(
            [
                f"Required behavioral statistic checks: {reference['required_statistic_checks']}; failed: {reference['failed_required_statistic_checks']}. Original scorer parity passed: {reference['original_item_probe_checks_passed']}.",
                "",
            ]
        )
        checks = pd.read_csv(output / "reference_evaluation/fidelity_checks.csv")
        checks.to_csv(destination / "fidelity_checks.csv", index=False)
        bad = checks[checks.required & ~checks.passed]
        if len(bad):
            lines.extend(
                [
                    "### Unreproduced Checks",
                    "",
                    descriptive_table(
                        bad,
                        [
                            "task",
                            "dataset",
                            "metric",
                            "condition",
                            "reference",
                            "observed",
                            "reference_interval_low",
                            "reference_interval_high",
                        ],
                    ),
                    "",
                    "**Adapted training is blocked.** These failures are retained, not repaired by changing features, labels, thresholds, seed selection or training settings.",
                    "",
                ]
            )
    for sub in ["reference_evaluation", "adapted_evaluation"]:
        path = output / sub / "statistics/summary.csv"
        if path.exists():
            table = pd.read_csv(path)
            paper = table[table.metric.eq("paper_statistic")]
            aggregate = []
            for condition, group in paper.groupby("condition"):
                aggregate.append(
                    dict(
                        condition=condition,
                        similarity_mean=group[group.task.eq("similarity")][
                            "mean"
                        ].mean(),
                        induction_mean=group[group.task.eq("induction")]["mean"].mean(),
                        nonmonotonicity=group[group.task.eq("nonmonotonicity")][
                            "mean"
                        ].iloc[0],
                        thematic=group[group.task.eq("thematic")]["mean"].iloc[0],
                    )
                )
            lines.extend(
                [
                    f'## {sub.replace("_"," ").title()}',
                    "",
                    descriptive_table(
                        pd.DataFrame(aggregate),
                        [
                            "condition",
                            "similarity_mean",
                            "induction_mean",
                            "nonmonotonicity",
                            "thematic",
                        ],
                    ),
                    "",
                    "Similarity/induction entries average separate dataset correlations descriptively, not pooled correlations. Use the saved per-dataset paired intervals for inference. Preference is not accuracy.",
                    "",
                ]
            )
            table.to_csv(destination / f"{sub}_summary.csv", index=False)
    adapted = []
    for p in (output / "semantic_models").glob("*/seed_*/manifest.json"):
        if p.parent.parent.name == "original_native":
            continue
        record = json.loads(p.read_text())
        adapted.append(
            dict(
                condition=p.parent.parent.name,
                seed=int(p.parent.name.split("_")[-1]),
                complete=record["complete"],
                converged=record["result"]["converged"],
                max_error=record["result"]["metrics"]["max_absolute_error"],
            )
        )
    if adapted:
        pd.DataFrame(adapted).to_csv(
            destination / "adapted_training_status.csv", index=False
        )
    forensic = output / "qa/released_training_target_consistency.csv"
    if forensic.exists():
        target = pd.read_csv(forensic)
        target.to_csv(
            destination / "released_training_target_consistency.csv", index=False
        )
        lines.extend(
            [
                "## Released Checkpoint Training-Target Consistency",
                "",
                descriptive_table(
                    target,
                    ["target_policy", "bce", "positive_recall", "max_absolute_error"],
                ),
                "",
                "This bounded source/data check evaluates the existing released ISC checkpoint0 on the two already defined training-target interpretations. Its much lower BCE/higher positive recall on literal legacy targets supports compatibility of the released weights with that loader behavior. It does not recover the historical RNG state or justify switching targets to obtain better human behavior. No additional training or behavioral experiment was launched from this check.",
                "",
            ]
        )
    lines.extend(
        [
            "## New-Data Profile and Remaining Differences",
            "",
            "Version2 corrected downstream seed binding before its behavioral evaluation: the strict reference shares fresh semantic0 across downstream seeds. Ten already completed native fits and their original Analysis2 draws were hash-verified and adopted unchanged. Four draft downstream fits with varying semantic seeds finished before the source-signature guard stopped that draft; they were not behaviorally evaluated, are excluded from the strict reference and remain preserved. No downstream behavior selected the correction or semantic seed.",
            "",
            "The upstream-faithful profile restores original biases/initialization, fixed30/Adam.05/batch64, dense task-conditioned BCE and original-style size/category/naming supervision. Existing Qwen assignments and all source matrices are frozen. Full targets retain the approved parser correction; the historical bug is not reintroduced into new-data training.",
            "",
            "The adapted arm is not identical data:293 objects, current feature inventory,32 reconstructed semantic classes plus3 auxiliary tasks (35 total), and auxiliary patterns for266 independently verified metadata mappings only. Unknown objects get no invented metadata targets. The missing33rd semantic-class assignments remain unreviewed; no labels or source matrices are changed to match behavior. Output capacity, semantic/auxiliary exposure and feature-task coverage still differ from the350-object original. The same epoch/optimizer policy does not imply equal numbers of optimizer updates across differently sized datasets.",
            "",
            "Human is the default adapted pilot, four seeds. Other enabled human/LLM/random conditions require explicit --conditions selection after both reference gates pass. Fixed30 may underfit a new matrix; actual error/convergence is saved, not hidden behind high all-negative accuracy or repaired by behavior-selected training. Matched downstream fits use each condition's own context matrix.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --dry-run",
            "python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --stage all --workers 4",
            "# Regenerate this local cached-native report without training:",
            "python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --config ISC-CI_LLM_validation/configs/upstream_faithful.json --stage report",
            "# Only after both frozen gates pass:",
            "python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --stage adapted --conditions human v2 v3_1_B v4_b_calibrated --workers 4",
            "```",
            "",
            "The original RSA functions require compatible Numba/llvmlite. Locally llvmlite0.45.1 is installed only under /private/tmp/iscci-original-rsa-deps and selected with PYTHONPATH; the global scientific environment is unchanged. No numerical substitute for the original bootstrap is used.",
            "",
            "Old entrypoint invocations without --profile retain legacy behavior for reproducibility; use the explicit new profile as the canonical original-first pipeline. Previously completed experiments/configurations/checkpoints are never overwritten.",
            "",
            "The profile now defaults to upstream_faithful_fresh.json, which trains its reference from scratch and has no draft-fit cache dependency. upstream_faithful.json is the explicit local cached-native replay configuration for the results reported here. Adapted --conditions specifies the evaluated cohort; include human when comparing it with LLM conditions. No adapted conditions have been fitted while the reference gate is failing.",
            "",
            f"Prior scientific artifact preservation: **{len(previous)} files unchanged**. Original source bodies, datasets and checkpoints are hash-pinned in protocol.json. CPU/runtime/explicit seeding differences and missing historical launcher/RNG provenance prevent claiming bitwise recreation of the authors' original fits.",
            "",
        ]
    )
    (destination / "RESULTS.md").write_text("\n".join(lines) + "\n")
    complete = bool(rsa.get("passed") and reference.get("passed"))
    result = dict(
        version=VERSION,
        reference_complete=complete,
        rsa_passed=rsa.get("passed"),
        downstream_passed=reference.get("passed"),
        adapted_semantic_fits=len(adapted),
        preserved_files=len(previous),
        outputs={
            p.name: sha256(p)
            for p in destination.iterdir()
            if p.is_file() and p.name != "manifest.json"
        },
    )
    atomic_json(destination / "manifest.json", result)
    return result
