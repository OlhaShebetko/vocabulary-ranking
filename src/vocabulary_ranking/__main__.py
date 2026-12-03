"""Package entry point; retain the existing ranking CLI."""
import argparse
import json
import sys
from .resources import prepare_lexical_resources


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "proposed-v2":
        from .v2.portable import main as portable_main
        return portable_main(args[1:])
    if args and args[0] == "download-sun397":
        from .datasets.sun_command import main as sun_main
        return sun_main(args[1:])
    if args and args[0] in {"download-models", "smoke-test-models"}:
        from .inference.commands import main as model_main
        return model_main(args[0], args[1:])
    if not args or args[0] != "prepare-lexical-resources":
        from .cli import main as rank_main
        return rank_main(args)
    parser = argparse.ArgumentParser(description="Prepare local official EFLLex/SUBTLEX-US text resources")
    parser.add_argument("--efllex", required=True)
    parser.add_argument("--subtlex-us", required=True)
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--skip-malformed", action="store_true")
    parser.add_argument("--efllex-version")
    parser.add_argument("--subtlex-version")
    options = parser.parse_args(args[1:])
    try:
        summary = prepare_lexical_resources(options.efllex, options.subtlex_us,
                 output_dir=options.output_dir, encoding=options.encoding,
                 skip_malformed=options.skip_malformed, efllex_version=options.efllex_version,
                 subtlex_version=options.subtlex_version)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Resource preparation failed: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
