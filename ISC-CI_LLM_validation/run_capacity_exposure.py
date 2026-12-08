#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining.capacity_exposure import main

if __name__=='__main__':raise SystemExit(main())
