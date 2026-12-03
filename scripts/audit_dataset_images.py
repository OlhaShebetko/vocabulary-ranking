"""Strict preflight and explicitly requested lossless local SUN397 repair."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vocabulary_ranking.datasets.image_audit import audit_datasets
from vocabulary_ranking.datasets.image_repair import repair_sun_images
from vocabulary_ranking.evaluation.checkpoints import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-a', type=Path, default=Path('data/dataset_a.json'))
    parser.add_argument('--dataset-b', type=Path, default=Path('data/dataset_b.json'))
    parser.add_argument('--report-dir', type=Path, default=Path('results/failure-diagnosis'))
    parser.add_argument('--repair-sun', action='store_true')
    args = parser.parse_args(argv)
    report = audit_datasets([args.dataset_a, args.dataset_b])
    atomic_json(args.report_dir/'strict_before.json', report)
    if args.repair_sun:
        repair_sun_images(args.dataset_b, report, args.report_dir)
        report = audit_datasets([args.dataset_a, args.dataset_b])
    atomic_json(args.report_dir/'strict_after.json', report)
    print(json.dumps({k:v for k,v in report.items() if k!='failures'},indent=2))
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
