#!/usr/bin/env python3
"""Offline setup and explicitly gated training for the matched NOVA experiment."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from semantic_retraining import nova_matched as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=[
        'prepare', 'classification-forecast', 'import-labels', 'preflight', 'report',
        'status', 'finalize-labels', 'smoke', 'stage1', 'stage2', 'ablation-plan', 'offline-ablations',
        'train', 'background', 'profile-stage1', 'profile-stage2'])
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--condition', choices=study.config()['conditions'])
    parser.add_argument('--seed', type=int, choices=range(4))
    parser.add_argument('--minimum', type=int, choices=[1, 4])
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    from semantic_retraining import nova_classification as classification, nova_setup as setup
    if args.stage == 'prepare': study.prepare()
    elif args.stage == 'classification-forecast': classification.forecast()
    elif args.stage == 'import-labels':
        if args.labels is None: parser.error('--labels is required')
        classification.import_final(args.labels)
    elif args.stage == 'preflight': setup.preflight()
    elif args.stage == 'report': setup.preparation_report()
    elif args.stage == 'status':
        from semantic_retraining.nova_handoff import readiness_status
        print(json.dumps(readiness_status(setup.status()), indent=2))
    elif args.stage == 'finalize-labels':
        from semantic_retraining.nova_handoff import finalize
        print(json.dumps(finalize(), indent=2))
    elif args.stage == 'smoke': setup.smoke()
    elif args.stage in ['train', 'background', 'profile-stage1', 'profile-stage2']:
        from semantic_retraining import nova_pipeline
        if args.stage == 'train': nova_pipeline.run(args.workers)
        elif args.stage == 'background': nova_pipeline.background(args.workers)
        else: nova_pipeline.profile(args.stage.removeprefix('profile-'))
    elif args.stage in ['stage1', 'stage2']:
        if args.condition is None or args.seed is None: parser.error('--condition and --seed are required')
        from semantic_retraining import nova_training as training
        if args.stage == 'stage1': training.semantic(args.condition, args.seed)
        else:
            if args.minimum is None: parser.error('--minimum is required')
            training.context(args.condition, args.minimum, args.seed)
    else:
        from semantic_retraining import nova_ablations
        if args.stage == 'ablation-plan': nova_ablations.freeze_plan()
        else: nova_ablations.construct()


if __name__ == '__main__':
    try: main()
    except Exception as error:
        print(json.dumps(dict(error=f'{type(error).__name__}: {error}',
            paid_collection_not_started=True)), file=sys.stderr)
        sys.exit(1)
