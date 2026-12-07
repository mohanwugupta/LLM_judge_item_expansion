"""Train and evaluate the prespecified 70-epoch ISC sensitivity analysis."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining import luna_epoch_extension as extension

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','train','summarize','controls','all'],default='all')
    args=parser.parse_args()
    if args.stage=='prepare':extension.prepare()
    elif args.stage=='train':extension.train()
    elif args.stage=='summarize':extension.summarize()
    elif args.stage=='controls':extension.controls70()
    else:extension.run_all()
