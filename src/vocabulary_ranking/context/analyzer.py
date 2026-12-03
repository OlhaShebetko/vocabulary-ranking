"""Context orchestration independent of the chosen caption model."""
from collections.abc import Sequence
from typing import Protocol

from ..config import ContextConfig
from ..models import DetectedObject, SceneContext
from ..vision.errors import InvalidImageError
from ..vision.image import ImageData
from .captioning import BLIPCaptionBackend, CaptionBackend, CaptionResult
from .extraction import RuleBasedContextExtractor


class ContextExtractor(Protocol):
    def extract(self, caption: CaptionResult, objects: Sequence[DetectedObject]) -> SceneContext: ...


class CaptionContextAnalyzer:
    """Implement ContextAnalyzer with replaceable caption and extraction stages."""

    def __init__(self, config: ContextConfig | None = None, *,
                 backend: CaptionBackend | None = None,
                 extractor: ContextExtractor | None = None) -> None:
        self.backend = backend if backend is not None else BLIPCaptionBackend(config)
        self.extractor = extractor if extractor is not None else RuleBasedContextExtractor()

    def analyze(self, image: object, objects: Sequence[DetectedObject]) -> SceneContext:
        if not isinstance(image, ImageData):
            raise InvalidImageError("CaptionContextAnalyzer expects prepared ImageData")
        if any(not isinstance(obj, DetectedObject) for obj in objects):
            raise ValueError("objects must contain DetectedObject instances")
        caption = self.backend.generate(image)
        return self.extractor.extract(caption, objects)
