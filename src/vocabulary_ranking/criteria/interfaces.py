"""Independent criterion functions may be composed into a scorer."""
from typing import Mapping, Protocol, Sequence
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate


class Criterion(Protocol):
    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext,
              target_level: CEFRLevel) -> float: ...


class CandidateScorer(Protocol):
    """Return raw values for all five named criteria; normalization follows."""
    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext,
              target_level: CEFRLevel) -> Mapping[str, float]: ...
