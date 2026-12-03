"""Prepare independent annotation references or import a human-validation panel."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vocabulary_ranking.datasets import load_dataset
from vocabulary_ranking.datasets.ground_truth import AnnotationReferenceBuilder, import_human_judgments
from vocabulary_ranking.evaluation.experiments import _plain


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--cefr-lexicon',default='data/cefr.csv')
    parser.add_argument('--lexical-statistics',default='data/lexical_statistics.csv')
    parser.add_argument('--human-judgments')
    parser.add_argument('--human-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        dataset=load_dataset(args.dataset)
        if args.human_judgments:
            prepared,agreement=import_human_judgments(dataset,args.human_judgments)
            if args.human_only:
                samples=tuple(s for s in prepared.samples if (s.ground_truth or {}).get('type')=='human_validated_subset')
                prepared=replace(prepared,metadata=replace(prepared.metadata,number_of_samples=len(samples)),samples=samples)
        else:
            if args.human_only:raise ValueError('--human-only requires --human-judgments')
            prepared=AnnotationReferenceBuilder(args.cefr_lexicon,args.lexical_statistics).references(dataset)
            agreement=None
        if args.output.resolve()==Path(args.dataset).resolve():
            raise ValueError('Use a new output file; annotation changes invalidate existing fingerprints')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(_plain(prepared),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        if agreement is not None:
            args.output.with_suffix('.agreement.json').write_text(json.dumps(agreement,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    except (OSError,ValueError,KeyError) as exc:
        parser.exit(2,f'Ground-truth preparation failed: {exc}\n')
    print(f'Independent references: {args.output}; {len(prepared.samples)} image/level samples')
    return 0


if __name__=='__main__':raise SystemExit(main())
