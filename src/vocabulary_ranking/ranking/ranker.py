"""Weighted aggregation and deterministic ordering of normalized criterion rows."""
from collections.abc import Sequence

from ..config import RankingWeights
from ..criteria.evaluator import CriterionMatrix
from ..models import CriterionScores, RankedWord, nonempty
from .aggregation import weighted_sum


def top_k(ranked_words: Sequence[RankedWord], k: int) -> list[RankedWord]:
    """Take up to k entries from an already ranked sequence, preserving ranks."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer")
    return list(ranked_words[:k])


class WeightedSumRanker:
    """R=0.25*C_vis+0.25*C_sem+0.20*C_level+0.15*C_edu+0.15*C_ctx by default.

    Validated nonnegative weights sum to 1 (absolute tolerance 1e-9). A convex
    combination of [0,1] scores is bounded in [0,1]; weighted_sum clamps only
    floating-point rounding and the accepted weight-sum tolerance.

    Order: final score descending, semantic score descending, word ascending.
    Ranks are consecutive one-based positions. Scores are retained unchanged.
    Equal final scores are exact float ties; no rounding tolerance is used in
    sorting, so a genuinely larger score always takes precedence.
    """

    def __init__(self, weights: RankingWeights | None = None) -> None:
        self.weights = weights if weights is not None else RankingWeights()
        if not isinstance(self.weights, RankingWeights):
            raise ValueError("weights must be validated RankingWeights")

    def rank(self, words: Sequence[str], scores: Sequence[CriterionScores]) -> list[RankedWord]:
        """Rank aligned words and normalized scores; reject ambiguous duplicates."""
        if len(words) != len(scores):
            raise ValueError("Words and score rows must have equal length")
        entries = []
        seen = set()
        for word, row in zip(words, scores):
            nonempty(word, "word")
            key = word.strip().casefold()
            if key in seen:
                raise ValueError(f"Duplicate candidate word: {word}")
            seen.add(key)
            if not isinstance(row, CriterionScores):
                raise ValueError("Expected normalized CriterionScores")
            entries.append((word, row, weighted_sum(row, self.weights)))
        entries.sort(key=lambda entry: (-entry[2], -entry[1].semantic, entry[0]))
        return [RankedWord(word, row, final, rank)
                for rank, (word, row, final) in enumerate(entries, start=1)]

    def rank_matrix(self, matrix: CriterionMatrix) -> list[RankedWord]:
        """Consume only normalized scores, never implicitly fall back to raw."""
        if any(row.normalized_scores is None for row in matrix.rows):
            raise ValueError("Normalize the criterion matrix before ranking")
        return self.rank([row.candidate.word for row in matrix.rows],
                         [row.normalized_scores for row in matrix.rows])

    def rank_top_k(self, words: Sequence[str], scores: Sequence[CriterionScores], k: int) -> list[RankedWord]:
        # Validate K before evaluating the ranking input.
        top_k([], k)
        return top_k(self.rank(words, scores), k)
