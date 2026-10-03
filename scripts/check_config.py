"""Validate weights without loading any ML components."""
import argparse
from vocabulary_ranking.config import RankingWeights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="configs/weights.json")
    args = parser.parse_args()
    print(RankingWeights.from_json(args.path))


if __name__ == "__main__":
    main()
