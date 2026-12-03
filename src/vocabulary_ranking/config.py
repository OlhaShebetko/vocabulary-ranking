"""Validated ranking settings and JSON configuration loading."""
from dataclasses import dataclass, field
import json
from math import isclose, isfinite
from pathlib import Path

from .models import CEFRLevel, nonempty, unit_interval


@dataclass(frozen=True)
class RankingWeights:
    visual: float = 0.25
    semantic: float = 0.25
    cefr: float = 0.20
    educational: float = 0.15
    context: float = 0.15

    def __post_init__(self) -> None:
        values = self.as_dict().values()
        if any(isinstance(v, bool) or not isfinite(v) or v < 0 for v in values):
            raise ValueError("Weights must be finite and nonnegative")
        if not isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Weights must sum to 1 (absolute tolerance 1e-9)")

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in
                ("visual", "semantic", "cefr", "educational", "context")}

    @classmethod
    def from_json(cls, path: str | Path) -> "RankingWeights":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class RankingConfig:
    target_level: CEFRLevel
    k: int
    weights: RankingWeights = field(default_factory=RankingWeights)

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_level", CEFRLevel(self.target_level))
        if not isinstance(self.weights, RankingWeights):
            raise ValueError("weights must be validated RankingWeights")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k <= 0:
            raise ValueError("K must be a positive integer")


@dataclass(frozen=True)
class DetectorConfig:
    """Ultralytics detection settings; unavailable CUDA falls back to CPU."""
    model: str = "yolo11n.pt"
    confidence_threshold: float = 0.25
    device: str = "auto"
    cache_dir: str | None = None
    local_files_only: bool = False

    def __post_init__(self) -> None:
        from .inference.runtime import validate_settings
        validate_settings(self)
        nonempty(self.model, "model")
        unit_interval(self.confidence_threshold, "confidence_threshold")
        if not isinstance(self.device, str):
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        valid = self.device in {"auto", "cpu", "cuda"}
        if self.device.startswith("cuda:"):
            valid = self.device[5:].isascii() and self.device[5:].isdigit()
        if not valid:
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")

    @classmethod
    def from_json(cls, path: str | Path) -> "DetectorConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ContextConfig:
    """Local BLIP caption generation, pinned weights and deterministic decoding."""
    model: str = "Salesforce/blip-image-captioning-base"
    revision: str = "82a37760796d32b1411fe092ab5d4e227313294b"
    device: str = "auto"
    max_new_tokens: int = 40
    local_files_only: bool = False
    cache_dir: str | None = None

    def __post_init__(self) -> None:
        from .inference.runtime import validate_settings
        validate_settings(self)
        nonempty(self.model, "model")
        nonempty(self.revision, "revision")
        # Device syntax and fallback policy match the detector configuration.
        DetectorConfig(model=self.model, device=self.device)
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int) or self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(self.local_files_only, bool):
            raise ValueError("local_files_only must be boolean")

    @classmethod
    def from_json(cls, path: str | Path) -> "ContextConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class VisualRelevanceWeights:
    confidence: float = 0.50
    area: float = 0.25
    count: float = 0.15
    position: float = 0.10

    def __post_init__(self) -> None:
        values = (self.confidence, self.area, self.count, self.position)
        for value in values:
            unit_interval(value, "visual sub-score weight")
        if not isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Visual weights must sum to 1 (absolute tolerance 1e-9)")


@dataclass(frozen=True)
class VisualRelevanceConfig:
    weights: VisualRelevanceWeights = field(default_factory=VisualRelevanceWeights)
    area_exponent: float = 0.5
    count_scale: float = 2.0

    def __post_init__(self) -> None:
        if not isinstance(self.weights, VisualRelevanceWeights):
            raise ValueError("weights must be VisualRelevanceWeights")
        for name in ("area_exponent", "count_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "VisualRelevanceConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if "weights" in values:
            values["weights"] = VisualRelevanceWeights(**values["weights"])
        return cls(**values)


@dataclass(frozen=True)
class SemanticRelevanceConfig:
    model: str = "openai/clip-vit-base-patch32"
    revision: str = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    device: str = "auto"
    prompt_template: str = "a photo of {word}"
    local_files_only: bool = False
    text_batch_size: int = 64
    image_cache_size: int = 4
    text_cache_size: int = 512
    cache_dir: str | None = None

    def __post_init__(self) -> None:
        from string import Formatter
        from .inference.runtime import validate_settings
        validate_settings(self)
        nonempty(self.model, "model")
        nonempty(self.revision, "revision")
        DetectorConfig(model=self.model, device=self.device)
        nonempty(self.prompt_template, "prompt_template")
        try:
            fields = [field for _, field, spec, conversion in Formatter().parse(self.prompt_template)
                      if field is not None]
            if not fields or any(field != "word" for field in fields):
                raise ValueError("Template must contain only {word} fields")
            self.prompt_template.format(word="test")
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError("Invalid prompt_template; use {word}") from exc
        for name in ("text_batch_size", "image_cache_size", "text_cache_size"):
            value = getattr(self, name)
            minimum = 1 if name == "text_batch_size" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.local_files_only, bool):
            raise ValueError("local_files_only must be boolean")

    @classmethod
    def from_json(cls, path: str | Path) -> "SemanticRelevanceConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class CEFRScoringConfig:
    decay_lambda: float = 1.0
    unknown_cefr: str = "default"
    unknown_score: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.decay_lambda, bool) or not isfinite(self.decay_lambda) or self.decay_lambda < 0:
            raise ValueError("decay_lambda must be finite and nonnegative")
        if self.unknown_cefr not in ("default", "zero", "error"):
            raise ValueError("unknown_cefr must be default, zero, or error")
        unit_interval(self.unknown_score, "unknown_score")

    @classmethod
    def from_json(cls, path: str | Path) -> "CEFRScoringConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class EducationalValueConfig:
    unknown_frequency: str = "default"
    unknown_score: float = 0.5

    def __post_init__(self) -> None:
        if self.unknown_frequency not in ("default", "zero", "error"):
            raise ValueError("unknown_frequency must be default, zero, or error")
        unit_interval(self.unknown_score, "unknown_score")

    @classmethod
    def from_json(cls, path: str | Path) -> "EducationalValueConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ContextualSuitabilityWeights:
    grounding: float = 0.40
    caption: float = 0.25
    scene: float = 0.20
    independent_sources: float = 0.10
    description: float = 0.05

    def __post_init__(self) -> None:
        values = [getattr(self, name) for name in ("grounding", "caption", "scene", "independent_sources", "description")]
        for value in values:
            unit_interval(value, "contextual weight")
        if not isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Contextual weights must sum to 1 (absolute tolerance 1e-9)")


@dataclass(frozen=True)
class ContextualSuitabilityConfig:
    weights: ContextualSuitabilityWeights = field(default_factory=ContextualSuitabilityWeights)
    related_concept_strength: float = 0.5
    corroboration_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.weights, ContextualSuitabilityWeights):
            raise ValueError("weights must be ContextualSuitabilityWeights")
        unit_interval(self.related_concept_strength, "related_concept_strength")
        if isinstance(self.corroboration_scale, bool) or not isfinite(self.corroboration_scale) or self.corroboration_scale <= 0:
            raise ValueError("corroboration_scale must be finite and positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "ContextualSuitabilityConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if "weights" in values:
            values["weights"] = ContextualSuitabilityWeights(**values["weights"])
        return cls(**values)
