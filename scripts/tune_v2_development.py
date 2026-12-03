"""Nested grouped development-only v2 search; no held-out or neural inference."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.v2.tuning import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiment.v2.tuning.json')
    args=parser.parse_args()
    run(Path(args.config).resolve())
