"""Validated domain entities independent of ML libraries."""
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Mapping


class CEFRLevel(str, Enum):
    A1 = "A1"
    A2 = "A2"
    B1 = "B1"
    B2 = "B2"
    C1 = "C1"
    C2 = "C2"

    @property
    def ordinal(self) -> int:
        """Ordered CEFR scale: A1=1, A2=2, B1=3, B2=4, C1=5, C2=6."""
        return tuple(CEFRLevel).index(self) + 1


def unit_interval(value: float, name: str) -> None:
    if isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and within [0, 1]")


def nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class DetectedObject:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    area_ratio: float

    def __post_init__(self) -> None:
        nonempty(self.label, "label")
        unit_interval(self.confidence, "confidence")
        unit_interval(self.area_ratio, "area_ratio")
        if len(self.bbox) != 4:
            raise ValueError("bbox must contain (x_min, y_min, x_max, y_max)")
        for coordinate in self.bbox:
            unit_interval(coordinate, "bbox coordinate")
        x_min, y_min, x_max, y_max = self.bbox
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("bbox must have positive width and height")
        object.__setattr__(self, "bbox", tuple(self.bbox))


    @property
    def center(self) -> tuple[float, float]:
        """Normalized center in the same image coordinate system as bbox."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass(frozen=True)
class ContextEvidence:
    """Trace one context value to a detector instance, caption, or rule."""
    category: str
    value: str
    source: str
    detail: str = ""
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.category not in {"scene_labels", "actions", "roles", "attributes", "related_concepts", "caption"}:
            raise ValueError("Invalid context evidence category")
        nonempty(self.value, "value")
        if self.source not in {"detector", "caption", "derived_context"}:
            raise ValueError("Invalid context evidence source")
        if self.confidence is not None:
            unit_interval(self.confidence, "confidence")


@dataclass(frozen=True)
class SceneContext:
    scene_labels: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()
    related_concepts: tuple[str, ...] = ()
    caption: str | None = None
    provenance: tuple[ContextEvidence, ...] = ()


@dataclass(frozen=True)
class VocabularyCandidate:
    word: str
    sources: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nonempty(self.word, "word")


@dataclass(frozen=True)
class CriterionScores:
    visual: float
    semantic: float
    cefr: float
    educational: float
    context: float

    def __post_init__(self) -> None:
        for name, value in self.as_dict().items():
            unit_interval(value, name)

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in
                ("visual", "semantic", "cefr", "educational", "context")}


@dataclass(frozen=True)
class RankedWord:
    word: str
    scores: CriterionScores
    final_score: float
    rank: int

    def __post_init__(self) -> None:
        nonempty(self.word, "word")
        unit_interval(self.final_score, "final_score")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
