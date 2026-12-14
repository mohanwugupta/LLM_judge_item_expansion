"""Frozen-reference mechanistic foundations study entry point."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from semantic_retraining.mechanistic_pipeline import main

if __name__ == '__main__':
    main()
