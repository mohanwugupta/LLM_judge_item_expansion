"""Entry point for the versioned hybrid ISC-CI study."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from semantic_retraining.hybrid_improvements_pipeline import main

if __name__=='__main__':main()
