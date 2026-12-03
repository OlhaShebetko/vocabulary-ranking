"""Ultralytics adapter: raw model results never escape this module."""
from collections.abc import Callable
from math import isfinite

from ..config import DetectorConfig
from ..models import DetectedObject, unit_interval
from .errors import InvalidImageError
from .image import ImageData


class InvalidDetectionOutputError(ValueError):
    """Model output violates the single-image detection contract."""


def resolve_device(configured: str, cuda_available: bool, device_count: int) -> str:
    """Resolve validated device settings with deterministic CPU fallback."""
    if configured == "cpu" or not cuda_available:
        return "cpu"
    index = int(configured.split(":")[1]) if configured.startswith("cuda:") else 0
    return f"cuda:{index}" if index < device_count else "cpu"


def _cuda_status() -> tuple[bool, int]:
    from ..inference.runtime import dependency
    torch = dependency("torch")
    available = torch.cuda.is_available()
    return available, torch.cuda.device_count() if available else 0


def _values(tensor: object) -> list:
    # Official Boxes fields are tensors; mocks need only implement tolist().
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu()
    result = tensor.tolist()
    if not isinstance(result, list):
        raise ValueError("Expected tensor values as a list")
    return result


class YOLOObjectDetector:
    """Implement ObjectDetector with lazy, cached model initialization.

    model and cuda_status are injectable for offline tests. Production uses
    ultralytics.YOLO and torch.cuda. The input must be prepared ImageData.
    """

    def __init__(self, config: DetectorConfig | None = None, *,
                 model: object | None = None,
                 cuda_status: Callable[[], tuple[bool, int]] | None = None) -> None:
        self.config = config if config is not None else DetectorConfig()
        self._model = model
        self._cuda_status = cuda_status or _cuda_status
        self._device: str | None = None
        self.inference_metadata: dict | None = None

    def load(self) -> None:
        """Initialize the exact cached checkpoint/device once, without an image."""
        if self._model is None:
            from ..inference.runtime import dependency, yolo_checkpoint, file_hash, YOLO_REVISION, ModelSetupError
            checkpoint = yolo_checkpoint(self.config)
            try:
                self._model = dependency("ultralytics").YOLO(str(checkpoint), task="detect")
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                raise ModelSetupError(f"Cannot load YOLO checkpoint {checkpoint}: {exc}; check inference dependencies") from exc
            self.inference_metadata = {"model_identifier": self.config.model,
                "revision": YOLO_REVISION if self.config.model == "yolo11n.pt" else "local-checkpoint",
                "weights_sha256": file_hash(checkpoint), "checkpoint_path": str(checkpoint)}
        if self._device is None:
            available, count = (False, 0) if self.config.device == "cpu" else self._cuda_status()
            self._device = resolve_device(self.config.device, available, count)
            print(f"Selected inference device: {self._device} (YOLO)", file=__import__('sys').stderr)
            if self.inference_metadata is not None:
                self.inference_metadata["selected_device"] = self._device

    def detect(self, image: object) -> list[DetectedObject]:
        if not isinstance(image, ImageData):
            raise InvalidImageError("YOLOObjectDetector expects prepared ImageData")
        self.load()
        results = self._model.predict(
            source=image.copy_rgb(), conf=self.config.confidence_threshold,
            device=self._device, verbose=False, stream=False,
        )
        return self._convert(results, image)

    def _convert(self, results: object, image: ImageData) -> list[DetectedObject]:
        try:
            if not isinstance(results, (list, tuple)) or len(results) != 1:
                raise ValueError("Expected exactly one image result")
            result = results[0]
            if tuple(result.orig_shape) != (image.height, image.width):
                raise ValueError("Model original image dimensions do not match input")
            boxes = result.boxes
            if boxes is None:
                raise ValueError("Missing detection boxes")
            coordinates = _values(boxes.xyxy)
            confidences = _values(boxes.conf)
            classes = _values(boxes.cls)
            if len(coordinates) != len(confidences) or len(classes) != len(coordinates):
                raise ValueError("Detection fields have inconsistent lengths")
            detections = []
            for bbox, confidence, class_id in zip(coordinates, confidences, classes):
                confidence = float(confidence)
                unit_interval(confidence, "confidence")
                class_number = float(class_id)
                if not isfinite(class_number) or class_number < 0 or not class_number.is_integer():
                    raise ValueError("Invalid class index")
                label = result.names[int(class_number)]
                if len(bbox) != 4:
                    raise ValueError("Expected four bbox coordinates")
                x1, y1, x2, y2 = map(float, bbox)
                normalized = (x1 / image.width, y1 / image.height,
                              x2 / image.width, y2 / image.height)
                area = ((x2 - x1) / image.width) * ((y2 - y1) / image.height)
                detection = DetectedObject(label, confidence, normalized, area)
                # Defensive threshold enforcement also applies to injected models.
                if confidence >= self.config.confidence_threshold:
                    detections.append(detection)
            return detections
        except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
            raise InvalidDetectionOutputError(f"Invalid YOLO detection output: {exc}") from exc
