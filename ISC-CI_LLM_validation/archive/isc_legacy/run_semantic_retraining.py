#!/usr/bin/env python3
"""Compatibility entry point for archived staged semantic workflows."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from semantic_retraining.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
