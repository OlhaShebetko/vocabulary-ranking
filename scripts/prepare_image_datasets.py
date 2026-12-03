"""Prepare all COCO val2017 and a deterministic SUN397 cross-domain subset."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.datasets.builders import prepare_image_datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco-val2017', required=True)
    parser.add_argument('--coco-annotations', required=True)
    parser.add_argument('--sun397', required=True)
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--cefr-lexicon', default='data/cefr.csv')
    parser.add_argument('--lexical-statistics', default='data/lexical_statistics.csv')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--expected-coco-images', type=int, default=5000)
    parser.add_argument('--sun-categories', type=int, default=100)
    parser.add_argument('--sun-per-category', type=int, default=20)
    args = parser.parse_args(argv)
    try:
        result = prepare_image_datasets(args.coco_val2017, args.coco_annotations, args.sun397,
            output_dir=args.output_dir, seed=args.seed, expected_coco_images=args.expected_coco_images,
            sun_categories=args.sun_categories, sun_per_category=args.sun_per_category,
            cefr_lexicon=args.cefr_lexicon, lexical_statistics=args.lexical_statistics)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'Dataset preparation failed: {exc}\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
