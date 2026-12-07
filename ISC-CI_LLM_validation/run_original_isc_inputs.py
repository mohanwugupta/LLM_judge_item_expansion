#!/usr/bin/env python3
"""Portable supplement for the original ISC reference data and ten checkpoints."""
import argparse
import json
from pathlib import Path

from semantic_inputs import check_inputs, install_inputs, write_bundle


def reference_paths():
    prefix = "ISC-CI_LLM_validation/upstream/IntegratedSemanticsControl/"
    return [
        prefix + name
        for name in [
            "analysis.py",
            "Simulations.ipynb",
            "data/leuven_size.csv",
            "data/object_features_in_context.pkl",
            *[f"models/csc_model_{seed}.torch" for seed in range(10)],
        ]
    ]


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--install", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    bundle = root / "ISC-CI_LLM_validation/inputs/original_isc_reference_inputs.tar.gz"
    manifest = root / "ISC-CI_LLM_validation/configs/original_isc_reference_inputs.json"
    if args.build:
        result = write_bundle(root, reference_paths(), bundle, manifest)
        print(
            json.dumps(
                {
                    "files": len(result["files"]),
                    "bundle_sha256": result["bundle_sha256"],
                    "bytes": bundle.stat().st_size,
                }
            )
        )
    else:
        result = (
            install_inputs(root, bundle, manifest)
            if args.install
            else check_inputs(root, manifest)
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
