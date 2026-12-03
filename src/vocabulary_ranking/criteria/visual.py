"""Interpretable, directly object-grounded baseline of C_vis(w, I, O)."""
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, sqrt

from ..config import VisualRelevanceConfig
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate
from ..vocabulary.normalization import EnglishLexicalNormalizer, LexicalNormalizer


@dataclass(frozen=True)
class VisualSubScores:
    confidence: float = 0.0
    area: float = 0.0
    count: float = 0.0
    position: float = 0.0


@dataclass(frozen=True)
class VisualRelevanceResult:
    sub_scores: VisualSubScores
    final_score: float
    instance_count: int
    matched_labels: tuple[str, ...]


class VisualRelevanceScorer:
    r"""Compute a convex combination of four normalized visual sub-scores.

    Let O_w contain instances whose complete single-word label has the same
    English lemma as w. Multiword labels do not ground their component words
    (e.g. 'hot dog' does not ground 'dog'); no synonyms or source-based inference
    are applied. For O_w empty, C_vis = 0 and all sub-scores are zero.

    Otherwise, n = |O_w|, A = max_i area_ratio_i, and (x_i,y_i) is the
    normalized bbox center in [0,1]^2. Define:

        s_conf = max_i confidence_i
        s_area = A**p,                  p > 0
        s_count = n / (n + tau),        tau > 0
        s_position = max_i [1 - sqrt(2)*hypot(x_i-1/2, y_i-1/2)]
        C_vis = a_conf*s_conf + a_area*s_area
              + a_count*s_count + a_position*s_position.

    A**p maps [0,1] monotonically onto [0,1]; p=1/2 boosts small visible
    regions without discontinuities. Count has diminishing returns, equals
    1/2 at n=tau, and approaches 1. Center distance is divided by the maximum
    distance sqrt(1/2), giving 1 at the center and 0 at a corner.

    Nonnegative internal weights sum to 1, so C_vis is bounded in [0,1].
    Set position weight to 0 (redistributing others) to disable its contribution.
    Component maxima can come from different instances: this summarizes best
    class-level evidence, not a single instance. Area uses the largest box,
    avoiding double-counting overlaps; repetition is handled solely by count.
    Pixels I are not inspected: geometry and confidence already come from O.
    """

    def __init__(self, config: VisualRelevanceConfig | None = None, *,
                 normalizer: LexicalNormalizer | None = None) -> None:
        self.config = config if config is not None else VisualRelevanceConfig()
        self.normalizer = normalizer if normalizer is not None else EnglishLexicalNormalizer()

    def evaluate(self, candidate: VocabularyCandidate,
                 objects: Sequence[DetectedObject]) -> VisualRelevanceResult:
        """Return the final value plus components for experiment interpretation."""
        word = self.normalizer.normalize(candidate.word)
        matches = []
        if len(word) == 1:
            matches = [obj for obj in objects if self.normalizer.normalize(obj.label) == word]
        if not matches:
            return VisualRelevanceResult(VisualSubScores(), 0.0, 0, ())
        n = len(matches)
        position = max(1 - sqrt(2) * hypot(obj.center[0] - 0.5, obj.center[1] - 0.5)
                       for obj in matches)
        scores = VisualSubScores(
            confidence=max(obj.confidence for obj in matches),
            area=max(obj.area_ratio for obj in matches) ** self.config.area_exponent,
            count=n / (n + self.config.count_scale),
            position=min(1.0, max(0.0, position)),
        )
        weights = self.config.weights
        total = sum(getattr(scores, name) * getattr(weights, name)
                    for name in ("confidence", "area", "count", "position"))
        # Clamp only rounding/accepted weight-sum tolerance at the endpoints.
        return VisualRelevanceResult(scores, min(1.0, max(0.0, total)), n,
                                     tuple(dict.fromkeys(obj.label for obj in matches)))

    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext,
              target_level: CEFRLevel) -> float:
        """Implement Criterion; image/context/CEFR do not alter visual grounding."""
        return self.evaluate(candidate, objects).final_score
