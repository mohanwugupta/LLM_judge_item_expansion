#!/usr/bin/env python3
"""Read-only NOVA/historical comparisons and figures."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from semantic_retraining.nova_comparisons import main

if __name__ == '__main__': main()
