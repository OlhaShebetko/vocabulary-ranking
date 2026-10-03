from typing import Protocol, Sequence
from ..models import DetectedObject, SceneContext


class ContextAnalyzer(Protocol):
    def analyze(self, image: object, objects: Sequence[DetectedObject]) -> SceneContext: ...
