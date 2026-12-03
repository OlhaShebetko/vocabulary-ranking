"""Command-line entry point for the complete local ranking method."""
import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
import sys

from . import config as settings
from .models import CEFRLevel
from .pipeline import VocabularyRankingPipeline, RankingResult
from .ranking.normalization import ScoreNormalizer
from .ranking.strategies import METHODS
from .vision.errors import ImageInputError


class CLIConfigError(ValueError):
    pass


def _positive_int(value: str) -> int:
    try:
        number = int(value)
        if number <= 0:
            raise ValueError
        return number
    except ValueError as exc:
        raise argparse.ArgumentTypeError("top-k must be a positive integer") from exc


def to_json_data(value):
    """Serialize dataclasses without deepcopy (including immutable mappings)."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        result = {field.name: to_json_data(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, RankingResult):
            result["candidate_count"] = value.candidate_count
        return result
    if isinstance(value, Mapping):
        return {str(key): to_json_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_json_data(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported JSON data type: {type(value).__name__}")


def _load_config(path: Path, device: str | None) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        allowed = {"cefr_lexicon", "lexical_statistics", "detector", "context", "semantic",
                   "visual", "cefr", "educational", "contextual", "weights", "normalization"}
        if not isinstance(data, dict) or set(data) - allowed:
            raise ValueError("Invalid or unknown pipeline config fields")
        result = {}
        for name in ("cefr_lexicon", "lexical_statistics"):
            value = data.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Provide {name} dataset path")
            resource = Path(value)
            resource = resource if resource.is_absolute() else path.parent / resource
            if not resource.is_file():
                raise ValueError(f"Missing {name} dataset: {resource}")
            result[name] = resource.resolve()
        classes = {"detector": settings.DetectorConfig, "context": settings.ContextConfig,
                   "semantic": settings.SemanticRelevanceConfig, "visual": settings.VisualRelevanceConfig,
                   "cefr": settings.CEFRScoringConfig, "educational": settings.EducationalValueConfig,
                   "contextual": settings.ContextualSuitabilityConfig}
        weight_classes = {"visual": settings.VisualRelevanceWeights, "contextual": settings.ContextualSuitabilityWeights}
        for name, cls in classes.items():
            values = data.get(name, {})
            if not isinstance(values, dict):
                raise ValueError(f"{name} config must be an object")
            values = dict(values)
            if device is not None and name in ("detector", "context", "semantic"):
                values["device"] = device
            model = values.get("model")
            if isinstance(model, str) and model.startswith(("./", "../")):
                values["model"] = str((path.parent/model).resolve())
            if "weights" in values and name in weight_classes:
                values["weights"] = weight_classes[name](**values["weights"])
            result[f"{name}_config"] = cls(**values)
        result["weights"] = settings.RankingWeights(**data.get("weights", {}))
        normalization = data.get("normalization", {})
        result["normalizer"] = ScoreNormalizer(**normalization)
        if result["normalizer"].strategy != "identity":
            raise ValueError("CLI supports identity; fitted min-max requires the Python API with training parameters")
        return result
    except (OSError, ValueError, TypeError) as exc:
        raise CLIConfigError(f"Configuration error: {exc}") from exc


def _table(result: RankingResult) -> str:
    rows = [["Rank", "Word", "Visual", "Semantic", "CEFR", "Educational", "Context", "Final"]]
    for word in result.ranked_words:
        scores = word.scores
        rows.append([str(word.rank), word.word, *[f"{value:.4f}" for value in (
            scores.visual, scores.semantic, scores.cefr, scores.educational, scores.context, word.final_score)]])
    widths = [max(len(row[i]) for row in rows) for i in range(8)]
    return "\n".join("  ".join(value.ljust(width) for value, width in zip(row, widths)) for row in rows)


def main(argv=None, *, pipeline_factory=None) -> int:
    parser = argparse.ArgumentParser(description="Rank English vocabulary from image objects and context")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--level", required=True, choices=[level.value for level in CEFRLevel])
    parser.add_argument("--top-k", type=_positive_int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ranking-method", choices=METHODS, default="proposed")
    parser.add_argument("--explain", action="store_true", help="Show evidence breakdown and weighted contributions")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N; override all model devices")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.json"))
    args = parser.parse_args(argv)
    try:
        configuration = _load_config(args.config, args.device)
        factory = pipeline_factory or VocabularyRankingPipeline.from_local_resources
        try:
            pipeline = factory(**configuration)
        except (ValueError, OSError) as exc:
            raise CLIConfigError(f"Configuration/dataset error: {exc}") from exc
        if args.ranking_method == "proposed":
            result = pipeline.rank_vocabulary(args.image, args.level, args.top_k)
        else:
            result = pipeline.rank_vocabulary(args.image, args.level, args.top_k,
                                              ranking_method=args.ranking_method)
    except CLIConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ImageInputError as exc:
        print(f"Error: Invalid image: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"Error: Missing ML dependency: {exc}. Install '.[vision,context,semantic]'.", file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        print(f"Error: Model/inference failure (check model path, local weights and device): {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Error: Evaluation failed: {exc}", file=sys.stderr)
        return 2
    explanations = result.explain() if args.explain else None
    if args.output:
        try:
            payload = to_json_data(result)
            if explanations is not None:
                payload["explanations"] = to_json_data(explanations)
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        except (OSError, TypeError, ValueError) as exc:
            print(f"Error: Cannot export JSON: {exc}", file=sys.stderr)
            return 2
    print(_table(result))
    if explanations is not None:
        for explanation in explanations:
            print(f"\nExplain: {explanation.word}")
            print(json.dumps(to_json_data(explanation), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
