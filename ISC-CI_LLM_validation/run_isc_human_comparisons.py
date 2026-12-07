#!/usr/bin/env python3
import argparse
from pathlib import Path
from semantic_retraining.human_study import (
    audit,
    baseline,
    planned_pairs,
    smoke,
    train_cohort,
    select_jobs,
)
from semantic_retraining.run_crosses import ROOT
from semantic_retraining.human_semantics import direct, task_rsa
from semantic_retraining.human_evaluation import (
    evaluate,
    statistics,
    representation_agreement,
)
from semantic_retraining.human_reporting import report
from semantic_retraining.human_study import require_transfer_gate
from semantic_retraining.provenance import validate_output_directory
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=[
            "plan",
            "audit",
            "baseline",
            "direct",
            "rsa",
            "smoke",
            "matched",
            "crossed",
            "evaluate",
            "statistics",
            "direct-statistics",
            "representations",
            "report",
            "all",
        ],
        default="plan",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/semantic_retraining_human_behavior_20261103",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "reports/semantic_retraining_human_behavior_20261103",
    )
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--condition")
    p.add_argument("--semantic-source")
    p.add_argument("--context-source")
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--all-seeds", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.seed is not None and args.seed not in range(4):
        p.error("Only paired seeds 0-3")
    if args.evaluate_only and args.stage == "smoke":
        p.error("Smoke trains diagnostic models; omit --evaluate-only or use evaluate")
    if args.stage not in ("matched", "crossed", "evaluate", "all", "plan") and any(
        [
            args.condition,
            args.semantic_source,
            args.context_source,
            args.seed is not None,
        ]
    ):
        p.error(
            "Source/seed filters apply to matched, crossed, or evaluate; direct/RSA stages audit all available models"
        )
    validate_output_directory(args.output_dir)
    validate_output_directory(args.report_dir)
    if args.stage == "all" and any(
        [
            args.condition,
            args.semantic_source,
            args.context_source,
            args.seed is not None,
        ]
    ):
        p.error(
            "Use matched/crossed/evaluate for subset selection; all means the complete approved cohort"
        )
    jobs = []
    if args.stage in ("matched", "crossed", "evaluate"):
        groups = [args.stage] if args.stage != "evaluate" else ["matched", "crossed"]
        for group in groups:
            try:
                jobs.extend(
                    select_jobs(
                        group,
                        args.condition,
                        args.semantic_source,
                        args.context_source,
                        args.seed,
                    )
                )
            except ValueError:
                if args.stage != "evaluate":
                    raise
        if not jobs:
            raise ValueError("No approved model matches evaluation filters")
    if args.dry_run or args.stage == "plan":
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "pairs": planned_pairs(),
                    "selected_jobs": jobs,
                    "new_downstream_models": 72,
                    "stage1_retraining": False,
                    "deferred_large_ensembles": True,
                    "output_directory": str(args.output_dir),
                    "seed_policy": "semantic seed == downstream seed, 0-3; omitted --seed means all four",
                },
                indent=2,
            )
        )
        return
    if args.stage == "all":
        audit(args.output_dir)
        baseline(args.output_dir, args.workers, args.evaluate_only)
        if not (args.output_dir / "direct/manifest.json").exists():
            direct(args.output_dir)
        if not (args.output_dir / "task_rsa/manifest.json").exists():
            task_rsa(args.output_dir)
        if args.evaluate_only:
            require_transfer_gate(args.output_dir)
        else:
            smoke(args.output_dir)
        if not args.evaluate_only:
            train_cohort(args.output_dir, "matched", args.workers, args.resume)
            train_cohort(args.output_dir, "crossed", args.workers, args.resume)
        evaluate(args.output_dir, args.workers)
        representation_agreement(args.output_dir)
        statistics(args.output_dir, args.workers)
        print(report(args.output_dir, args.report_dir)["complete"])
        return
    if args.stage == "audit":
        audit(args.output_dir)
    if args.stage == "direct":
        direct(args.output_dir)
    if args.stage == "rsa":
        task_rsa(args.output_dir)
    if args.stage == "smoke":
        print(smoke(args.output_dir))
    if args.stage == "evaluate":
        print(evaluate(args.output_dir, args.workers, jobs))
    if args.stage == "statistics":
        statistics(args.output_dir, args.workers)
    if args.stage == "direct-statistics":
        statistics(args.output_dir, args.workers, False)
    if args.stage == "representations":
        representation_agreement(args.output_dir)
    if args.stage == "report":
        print(report(args.output_dir, args.report_dir)["complete"])
    if args.stage in ("matched", "crossed"):
        if args.evaluate_only:
            evaluate(args.output_dir, args.workers, jobs)
        else:
            train_cohort(args.output_dir, args.stage, args.workers, args.resume, jobs)
    if args.stage == "baseline":
        gate = baseline(args.output_dir, args.workers, args.evaluate_only)
        print(gate)
        if not gate["passed"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
