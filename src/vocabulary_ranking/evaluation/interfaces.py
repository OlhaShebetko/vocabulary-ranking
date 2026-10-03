"""Offline evaluation contract; concrete metrics and datasets come later."""
from typing import Mapping, Protocol, Sequence
from ..models import RankedWord


class RankingEvaluator(Protocol):
    def evaluate(self, predicted: Sequence[RankedWord],
                 reference: Sequence[str]) -> Mapping[str, float]: ...
