"""Normalization is a replaceable batch stage, separate from aggregation."""
from typing import Mapping, Protocol, Sequence
from ..models import CriterionScores


class ScoreNormalizer(Protocol):
    """Preserve row order and count; emit scores in [0, 1]."""
    def normalize(self, scores: Sequence[Mapping[str, float]]) -> list[CriterionScores]: ...


class UnitIntervalNormalizer:
    """Validate already calibrated [0, 1] scores without changing their scale."""
    def normalize(self, scores: Sequence[Mapping[str, float]]) -> list[CriterionScores]:
        return [CriterionScores(**row) for row in scores]
