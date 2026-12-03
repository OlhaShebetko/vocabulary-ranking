"""Offline evaluation contract; metric implementations live in metrics.py."""
from typing import Mapping, Protocol, Sequence
from ..models import RankedWord


class RankingEvaluator(Protocol):
    def evaluate(self, predicted: Sequence[RankedWord],
                 reference: Sequence[str]) -> Mapping[str, float]: ...
