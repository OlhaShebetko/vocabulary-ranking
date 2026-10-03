"""Validated ranking settings and JSON configuration loading."""
from dataclasses import dataclass, field
import json
from math import isclose, isfinite
from pathlib import Path

from .models import CEFRLevel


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
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k <= 0:
            raise ValueError("K must be a positive integer")
