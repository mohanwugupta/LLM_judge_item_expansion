"""Isolated, matched-only no-prevalence-cutoff experiment."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining.rare_feature_sensitivity import main

if __name__=='__main__':raise SystemExit(main())
