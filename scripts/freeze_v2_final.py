"""Final weight-only development optimization and immutable fixed-method freeze."""
import argparse
from vocabulary_ranking.v2.final_freeze import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/experiment.v2.final-selection.json')
    args=parser.parse_args();run(args.config)


if __name__=='__main__':main()
