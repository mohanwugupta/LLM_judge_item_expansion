"""Resume original ISC control fits and then write their human comparisons."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_retraining import luna_control_learning as control

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run','compare','all'],default='all')
    args=p.parse_args()
    if args.stage=='prepare':control.prepare()
    if args.stage in ['run','all']:control.run()
    if args.stage in ['compare','all']:control.compare()
