"""Comparable ranking strategies consuming the same normalized candidate matrix."""
from collections.abc import Sequence
from typing import Protocol

from ..config import RankingWeights
from ..criteria.evaluator import CriterionMatrix
from ..models import CriterionScores, RankedWord
from .ranker import WeightedSumRanker

METHODS = ("proposed", "visual", "semantic", "cefr", "educational")


class RankingStrategy(Protocol):
    weights: RankingWeights
    def rank(self, words: Sequence[str], scores: Sequence[CriterionScores]) -> list[RankedWord]: ...
    def rank_matrix(self, matrix: CriterionMatrix) -> list[RankedWord]: ...


class SingleCriterionRanker:
    """R=C_selected; only alphabetical ordering breaks exact selected-score ties.

    Candidate generation, normalization and filtering never occur in a ranker.
    Every output retains all five criterion scores for fair comparisons.
    """
    def __init__(self, criterion: str) -> None:
        if criterion not in METHODS[1:]:
            raise ValueError("Unknown baseline criterion")
        self.criterion = criterion
        self.weights = RankingWeights(**{name: float(name == criterion)
            for name in ("visual", "semantic", "cefr", "educational", "context")})
        self._validation_ranker = WeightedSumRanker(self.weights)

    def rank(self, words: Sequence[str], scores: Sequence[CriterionScores]) -> list[RankedWord]:
        entries = self._validation_ranker.rank(words, scores)
        entries.sort(key=lambda entry: (-getattr(entry.scores, self.criterion), entry.word))
        return [RankedWord(entry.word, entry.scores, getattr(entry.scores, self.criterion), rank)
                for rank, entry in enumerate(entries, start=1)]

    def rank_matrix(self, matrix: CriterionMatrix) -> list[RankedWord]:
        if any(row.normalized_scores is None for row in matrix.rows):
            raise ValueError("Normalize the criterion matrix before ranking")
        return self.rank([row.candidate.word for row in matrix.rows],
                         [row.normalized_scores for row in matrix.rows])


class BaselineVisual(SingleCriterionRanker):
    def __init__(self) -> None:
        super().__init__("visual")


class BaselineSemantic(SingleCriterionRanker):
    def __init__(self) -> None:
        super().__init__("semantic")


class BaselineCEFR(SingleCriterionRanker):
    def __init__(self) -> None:
        super().__init__("cefr")


class BaselineEducational(SingleCriterionRanker):
    def __init__(self) -> None:
        super().__init__("educational")


def create_ranker(method: str = "proposed", weights: RankingWeights | None = None) -> RankingStrategy:
    if method == "proposed":
        return WeightedSumRanker(weights)
    classes = {"visual": BaselineVisual, "semantic": BaselineSemantic,
               "cefr": BaselineCEFR, "educational": BaselineEducational}
    if method not in classes:
        raise ValueError(f"Unknown ranking method: {method}")
    return classes[method]()


def compare_rankings(matrix: CriterionMatrix, weights: RankingWeights | None = None) -> dict[str, list[RankedWord]]:
    """Evaluate all strategies on one exact matrix, without re-running ML stages."""
    return {method: create_ranker(method, weights).rank_matrix(matrix) for method in METHODS}
