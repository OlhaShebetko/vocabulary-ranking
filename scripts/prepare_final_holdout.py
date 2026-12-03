"""Create or verify the final blind holdout; never run inference or evaluation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.datasets.holdout import prepare_holdout,verify_holdout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root',default='data/raw/coco/train2017')
    parser.add_argument('--annotations',default='data/raw/coco/annotations')
    parser.add_argument('--output',default='data/final_holdout_v2')
    parser.add_argument('--dataset-a',default='data/dataset_a.json')
    parser.add_argument('--dataset-b',default='data/dataset_b.json')
    parser.add_argument('--cefr',default='data/cefr.csv');parser.add_argument('--frequency',default='data/lexical_statistics.csv')
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        manifest=verify_holdout(args.output);print('Verified frozen manifest:',manifest['number_of_physical_images'],'images')
    else:
        prepare_holdout(args.train_root,args.annotations,output_dir=args.output,dataset_a=args.dataset_a,dataset_b=args.dataset_b,
            cefr=args.cefr,frequency=args.frequency,seed=args.seed,workers=args.workers)


if __name__=='__main__':main()
