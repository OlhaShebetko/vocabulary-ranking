from ..config import RankingWeights
from ..models import CriterionScores


def weighted_sum(scores: CriterionScores, weights: RankingWeights) -> float:
    """R(w) = alpha*C_vis + beta*C_sem + gamma*C_level + delta*C_edu + epsilon*C_ctx."""
    result = sum(value * weights.as_dict()[name] for name, value in scores.as_dict().items())
    # Guard against rounding and the accepted tolerance of the weight sum.
    return min(1.0, max(0.0, result))
