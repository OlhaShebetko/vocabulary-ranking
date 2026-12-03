"""Run the local, development-only tuning and frozen final evaluation protocol."""
import argparse
import logging
from pathlib import Path
import sys

# Support execution from a source checkout as well as an installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vocabulary_ranking.evaluation.protocol import FullExperimentProtocol, load_protocol_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Local JSON protocol configuration")
    parser.add_argument("--resume", action="store_true", help="Resume exact compatible checkpoints or an already-frozen interrupted run; never retune after freeze")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = load_protocol_config(args.config)
        frozen = FullExperimentProtocol(config).run(resume=args.resume)
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        logging.error("Experiment failed: %s", exc)
        return 2
    print(f"Results: {config.output_dir / 'final'}")
    print(f"Frozen configuration: {frozen.configuration_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
