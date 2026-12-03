"""Offline metric adapter for RankedWord results or ordered word identifiers."""
from collections.abc import Sequence

from ..models import RankedWord
from .metrics import Relevance, average_precision, f1_at_k, ndcg_at_k, precision_at_k, recall_at_k, _k


class RankingMetricsEvaluator:
    def __init__(self, k: int = 10) -> None:
        _k(k)
        self.k = k

    def evaluate(self, predicted: Sequence[RankedWord] | Sequence[str], reference: Relevance) -> dict[str,float]:
        """Evaluate the supplied order; do not sort or mutate prediction ranks."""
        words = [item.word if isinstance(item,RankedWord) else item for item in predicted]
        # Materialize iterable reference once for all five metrics.
        reference = reference if hasattr(reference,"items") else tuple(reference)
        return {f"precision@{self.k}":precision_at_k(words,reference,self.k),
                f"recall@{self.k}":recall_at_k(words,reference,self.k),
                f"ndcg@{self.k}":ndcg_at_k(words,reference,self.k),
                f"f1@{self.k}":f1_at_k(words,reference,self.k),
                "average_precision":average_precision(words,reference)}
