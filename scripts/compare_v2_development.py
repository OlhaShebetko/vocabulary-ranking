"""Development-only v1/v2 evidence comparison, never final evaluation/tuning."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.v2.development import load_development,compare
from vocabulary_ranking.datasets.research import ExperimentConfig


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/experiment.v2.development.json')
    parser.add_argument('--worker-index',type=int);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();path=Path(args.config).resolve();config=json.loads(path.read_text())
    if config.get('method_version')!='v2' or config.get('phase')!='development':raise ValueError('v2 development configuration required')
    for key in ('dataset_a','split_manifest','output_dir','evidence_source'):
        if key in config:config[key]=str((path.parent/config[key]).resolve())
    if 'evidence_sources' in config:config['evidence_sources']=[str((path.parent/p).resolve()) for p in config['evidence_sources']]
    base=dict(config['base'])
    for key in ('cefr_lexicon','lexical_statistics'):base[key]=str((path.parent/base[key]).resolve())
    if args.worker_index is not None:config['_worker']=(args.worker_index,args.workers)
    partition=load_development(config['dataset_a'],config['split_manifest'])
    compare(partition,config,ExperimentConfig.from_dict(base))


if __name__=='__main__':main()
