#!/usr/bin/env python3
"""Mechanism diagnostics first; no behavioral tuning or broad retraining sweep."""
import argparse
from pathlib import Path
from semantic_retraining.encoder_diagnostics import (
    audit,
    run_trace,
    run_contexts,
    run_geometry,
    ROOT,
)
from semantic_retraining.encoder_ablation import freeze_decisions, train_ablations
from semantic_retraining.encoder_evaluation import (
    evaluate_ablations,
    supplement_geometry,
)
from semantic_retraining.encoder_report import report
from semantic_retraining.encoder_schedule_probe import run as schedule_probe
from semantic_retraining.encoder_count_probe import run as count_probe


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=[
            "audit",
            "trace",
            "contexts",
            "geometry",
            "diagnostics",
            "decisions",
            "train",
            "evaluate",
            "evaluation-geometry",
            "schedule-probe",
            "count-probe",
            "report",
            "all",
        ],
        default="diagnostics",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/semantic_retraining_encoder_diagnostics_20261103",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "reports/semantic_retraining_encoder_diagnostics_20261103",
    )
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive worker count required")
    if args.evaluate_only and args.stage == "train":
        p.error("Use evaluate or all --evaluate-only; training is disabled")
    if args.dry_run:
        print(
            {
                "stage": args.stage,
                "diagnostic_conditions": 6,
                "seeds": 4,
                "training_executed": False,
                "training_planned": args.stage in ["train", "all", "schedule-probe"]
                and not args.evaluate_only,
                "new_semantic_models": (
                    16
                    if args.stage in ["train", "all"] and not args.evaluate_only
                    else 0
                ),
                "new_downstream_models": (
                    (
                        20
                        if args.stage == "all"
                        else (
                            16
                            if args.stage == "train"
                            else 4 if args.stage == "schedule-probe" else 0
                        )
                    )
                    if not args.evaluate_only
                    else 0
                ),
                "A1_status": "blocked_independent_labels_required",
            }
        )
        return
    if args.stage == "all":
        audit(args.output_dir)
        for name, function in [
            ("trace", run_trace),
            ("contexts", lambda p: run_contexts(p, args.workers)),
            ("geometry", run_geometry),
        ]:
            if not (args.output_dir / name / "manifest.json").exists():
                function(args.output_dir)
        freeze_decisions(args.output_dir)
        if not args.evaluate_only:
            train_ablations(args.output_dir, args.workers)
        evaluate_ablations(args.output_dir, args.workers)
        schedule_probe(args.output_dir, args.workers, args.evaluate_only)
        count_probe(args.output_dir)
        print(report(args.output_dir, args.report_dir)["complete"])
        return
    if args.stage in ["audit", "diagnostics"]:
        audit(args.output_dir)
    if args.stage in ["trace", "diagnostics"]:
        run_trace(args.output_dir)
    if args.stage in ["contexts", "diagnostics"]:
        run_contexts(args.output_dir, args.workers)
    if args.stage in ["geometry", "diagnostics"]:
        run_geometry(args.output_dir)
    if args.stage == "decisions":
        freeze_decisions(args.output_dir)
    if args.stage == "train":
        train_ablations(args.output_dir, args.workers)
    if args.stage == "evaluate":
        evaluate_ablations(args.output_dir, args.workers)
    if args.stage == "schedule-probe":
        schedule_probe(args.output_dir, args.workers, args.evaluate_only)
    if args.stage == "count-probe":
        count_probe(args.output_dir)
    if args.stage == "evaluation-geometry":
        supplement_geometry(args.output_dir)
    if args.stage == "report":
        print(report(args.output_dir, args.report_dir)["complete"])


if __name__ == "__main__":
    main()
