"""Entry point for the frozen environmental/computational interaction study."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from semantic_retraining.environment_interactions_pipeline import main
if __name__=='__main__':main()
