"""Train and compare full-domain source-only V4 through the original ISC trainer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining.source_v4 import main
if __name__=='__main__':main()
