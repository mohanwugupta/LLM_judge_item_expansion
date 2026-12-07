#!/usr/bin/env python3
"""Run only the frozen mean-neutral padding intervention; never trains models."""

import argparse
from pathlib import Path

from semantic_retraining.mean_neutral_padding import (
    DEFAULT_OUTPUT,
    DEFAULT_REPORT,
    run,
    report,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args.output_dir)
    print(report(args.output_dir, args.report_dir)["complete"])


if __name__ == "__main__":
    main()
