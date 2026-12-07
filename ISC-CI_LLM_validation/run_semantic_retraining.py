#!/usr/bin/env python3
"""Full-domain ISC40 and matched ISC-CI by default; historical profiles remain explicit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--profile",
        choices=["full-domain-isc", "native-isc", "archived-native", "legacy", "upstream-faithful"],
        default="full-domain-isc",
    )
    parser.add_argument("--accept-documented-isc-limitations", action="store_true")
    profile, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if profile.profile == "full-domain-isc":
        from semantic_retraining.full_domain40 import main as entry
    elif profile.profile == "native-isc":
        if profile.accept_documented_isc_limitations:
            parser.error(
                "The old scoped opt-in is archived; use the original-human reference stage first"
            )
        from isc_training import main as entry
    elif profile.profile == "archived-native":
        stage_parser = argparse.ArgumentParser(add_help=False)
        stage_parser.add_argument("--stage")
        stage_parser.add_argument("--dry-run", action="store_true")
        stage, _ = stage_parser.parse_known_args(remaining)
        if stage.stage == "train" and not stage.dry_run:
            if profile.accept_documented_isc_limitations:
                from semantic_retraining.isc_remediation_report import (
                    require_practical_review,
                )

                require_practical_review()
            else:
                from semantic_retraining.isc_paper import require_full_replication

                require_full_replication()
        from semantic_retraining.native_isc import main as entry
    elif profile.profile == "upstream-faithful":
        from semantic_retraining.upstream_faithful import main as entry

        if not any(
            arg == "--config" or arg.startswith("--config=") for arg in remaining
        ):
            remaining = [
                "--config",
                str(Path(__file__).parent / "configs/upstream_faithful_fresh.json"),
                *remaining,
            ]
    else:
        from semantic_retraining.cli import main as entry
    return entry(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
