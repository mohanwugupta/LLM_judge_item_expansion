#!/usr/bin/env python3
"""User-revised NOVA-only training entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from semantic_retraining.nova_only_training import main

if __name__ == '__main__':
    main()
