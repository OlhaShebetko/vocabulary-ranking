"""Interpretable target-level suitability with explicit unknown handling."""
from dataclasses import dataclass
from math import exp
from typing import Sequence

from ..cefr.provider import CEFRProvider
from ..config import CEFRScoringConfig
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate


class UnknownCEFRLevelError(ValueError):
    """Unknown annotation under the strict 'error' policy."""


@dataclass(frozen=True)
class CEFRRelevanceResult:
    word: str
    word_level: CEFRLevel | None
    target_level: CEFRLevel
    unknown_cefr: bool
    policy: str
    final_score: float


class CEFRSuitabilityScorer:
    r"""C_level(w,L) = exp(-lambda * |ordinal(L_w)-ordinal(L)|).

    lambda >= 0 controls decay over the ordered A1=1,...,C2=6 scale. For
    annotated words the score is in (0,1], symmetric about the target, and
    equals 1 at the target level. Floating-point underflow can yield 0 for very
    large lambda. lambda=0 disables level-distance discrimination.

    Missing annotation stays None. 'default' emits configured unknown_score;
    'zero' emits 0; 'error' raises UnknownCEFRLevelError. evaluate() preserves
    the unknown flag and policy; score() exposes the scalar Criterion interface.
    """

    def __init__(self, provider: CEFRProvider, config: CEFRScoringConfig | None = None) -> None:
        self.provider = provider
        self.config = config if config is not None else CEFRScoringConfig()

    def evaluate(self, candidate: VocabularyCandidate, target_level: CEFRLevel) -> CEFRRelevanceResult:
        target = CEFRLevel(target_level)
        annotation = self.provider.get_level(candidate.word)
        level = CEFRLevel(annotation) if annotation is not None else None
        if level is None:
            if self.config.unknown_cefr == "error":
                raise UnknownCEFRLevelError(f"No CEFR annotation for {candidate.word}")
            score = self.config.unknown_score if self.config.unknown_cefr == "default" else 0.0
        else:
            distance = abs(level.ordinal - target.ordinal)
            # Handle distance=0 before multiplying (very large finite lambda).
            score = 1.0 if distance == 0 else exp(-self.config.decay_lambda * distance)
        return CEFRRelevanceResult(candidate.word, level, target, level is None,
                                   self.config.unknown_cefr, score)

    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext,
              target_level: CEFRLevel) -> float:
        """Criterion adapter; CEFR suitability does not depend on image/context."""
        return self.evaluate(candidate, target_level).final_score
