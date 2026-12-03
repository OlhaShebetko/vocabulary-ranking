"""Read-only diagnostics of a completed experiment using stored criterion matrices."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.evaluation.diagnostics import analyze


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=Path('results/scientific-coco-sun-v1'))
    parser.add_argument('--dataset-a',type=Path,default=Path('data/dataset_a.json'))
    parser.add_argument('--dataset-b',type=Path,default=Path('data/dataset_b.json'))
    parser.add_argument('--split-manifest',type=Path,default=Path('data/splits/dataset_a_split.json'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args(argv)
    output=analyze(args.experiment,args.dataset_a,args.dataset_b,args.split_manifest,output=args.output,seed=args.seed)
    print(f'Diagnostics: {output}; no neural inference or retuning performed')
    return 0


if __name__=='__main__': raise SystemExit(main())
