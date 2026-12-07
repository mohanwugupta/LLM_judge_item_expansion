"""Run only the authorized full-domain V3-B semantic-training pilot."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining.compact_pilot import main
if __name__=='__main__':main()
