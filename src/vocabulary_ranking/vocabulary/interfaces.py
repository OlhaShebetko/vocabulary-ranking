from typing import Protocol, Sequence
from ..models import DetectedObject, SceneContext, VocabularyCandidate


class VocabularyGenerator(Protocol):
    """Return unique English candidates, merging provenance for repeated words."""
    def generate(self, objects: Sequence[DetectedObject], context: SceneContext) -> list[VocabularyCandidate]: ...
