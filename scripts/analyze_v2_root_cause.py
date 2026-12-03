"""Diagnose saved development OOF results without tuning or model inference."""
import argparse
from vocabulary_ranking.v2.root_cause import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-development-references',action='store_true',help='Allow guarded read of original development reference labels only')
    args=parser.parse_args()
    if not args.allow_development_references:parser.error('Word-level diagnosis requires approved --allow-development-references')
    run(allow_development_references=args.allow_development_references)


if __name__=='__main__':main()
