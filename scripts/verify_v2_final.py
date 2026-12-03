"""Verify the exact frozen method and dependency versions without holdout access."""
import argparse
from importlib.metadata import PackageNotFoundError,version
from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.v2.final_freeze import load_for_final_evaluation


def verify(config_path,record_path,expected_sha256):
    frozen=load_for_final_evaluation(config_path,record_path,expected_sha256)
    for package,expected in frozen.to_dict()['runtime']['optimization_packages'].items():
        try:actual=version(package)
        except PackageNotFoundError as exc:raise DataLeakageError('Frozen dependency missing: '+package) from exc
        if actual!=expected:raise DataLeakageError('Frozen dependency version drift: '+package)
    return frozen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiment.v2.final.json')
    parser.add_argument('--record',default='results/scientific-coco-v2-development/final_freeze/freeze_record.json')
    parser.add_argument('--expected-sha256',required=True,help='Trusted config file checksum from the freeze report')
    args=parser.parse_args();frozen=verify(args.config,args.record,args.expected_sha256)
    print('Frozen config, record, sources, resources and package versions verified.')
    print('Architecture: v1 candidates / v2 Context / five criteria / K=5')
    print('Weights:',frozen.to_dict()['weights'])
    print('No holdout was opened or evaluated.')


if __name__=='__main__':main()
