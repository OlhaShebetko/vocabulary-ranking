"""SUN397 acquisition CLI, independent of inference and tuning."""
import argparse
import json
import tarfile
from pathlib import Path
from .sun_acquisition import download_sun397, SUNDownloadError


def main(argv=None):
    parser = argparse.ArgumentParser(description='Download pinned full SUN397 archive and extract only a seeded evaluation subset')
    parser.add_argument('--output-dir',default='data/SUN397_subset')
    parser.add_argument('--cache-dir',default='.cache/datasets')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--categories',type=int,default=100)
    parser.add_argument('--per-category',type=int,default=20)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--delete-archive',action='store_true',help='Delete only the dedicated cached archive after successful validation')
    overlap = parser.add_mutually_exclusive_group()
    overlap.add_argument('--dataset-a',help='Prepared Dataset A JSON for SHA-256 overlap checking')
    overlap.add_argument('--coco-val2017',help='Raw COCO images for overlap checking before dataset JSON preparation')
    args = parser.parse_args(argv)
    try:
        report = download_sun397(args.output_dir,cache_dir=args.cache_dir,seed=args.seed,
            categories=args.categories,per_category=args.per_category,local_files_only=args.offline,
            delete_archive=args.delete_archive,dataset_a=args.dataset_a,coco_val2017=args.coco_val2017)
    except (SUNDownloadError, OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        parser.exit(2,f'SUN397 preparation failed: {exc}\n')
    print(json.dumps({'output_dir':report['output_dir'],'dataset_role':report['dataset_role'],
        'selection':report['selection'],'unique_images':report['unique_images'],
        'archive_cached':report['archive_cached'], 'dataset_a_overlap_check':report.get('current_dataset_a_overlap_check',report['dataset_a_overlap_check']),
        'manifest':str(Path(args.output_dir)/'subset_manifest.json')},indent=2))
    return 0
