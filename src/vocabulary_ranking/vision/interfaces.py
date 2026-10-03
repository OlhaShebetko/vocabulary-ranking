"""Image preprocessing and object detection extension points."""
from typing import Protocol
from ..models import DetectedObject


class ImagePreprocessor(Protocol):
    def preprocess(self, image: object) -> object: ...


class ObjectDetector(Protocol):
    def detect(self, image: object) -> list[DetectedObject]: ...
