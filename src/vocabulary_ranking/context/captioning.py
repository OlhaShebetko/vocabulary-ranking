"""Replaceable local caption backend; Transformers details stay here."""
from dataclasses import dataclass
from typing import Protocol

from ..config import ContextConfig
from ..vision.image import ImageData
from ..vision.errors import InvalidImageError


class InvalidCaptionOutputError(ValueError):
    """Caption model did not return one valid text description."""


@dataclass(frozen=True)
class CaptionResult:
    text: str
    model: str
    revision: str
    # Token likelihood is not a calibrated scene confidence; leave it unknown.
    confidence: float | None = None


class CaptionBackend(Protocol):
    def generate(self, image: ImageData) -> CaptionResult: ...


class BLIPCaptionBackend:
    """Lazy BLIP model, eval/inference mode, greedy generation without sampling."""

    def __init__(self, config: ContextConfig | None = None, *,
                 processor: object | None = None, model: object | None = None,
                 torch_module: object | None = None) -> None:
        self.config = config or ContextConfig()
        if (processor is None) != (model is None):
            raise ValueError("Inject both processor and model together")
        self._processor = processor
        self._model = model
        self._torch = torch_module
        self._device: str | None = None
        self.inference_metadata: dict | None = None

    def load(self) -> None:
        """Initialize the configured pinned model once, without inference."""
        self._load()

    def _load(self) -> None:
        if self._device is not None:
            return
        from ..inference.runtime import (dependency, selected_device, hf_kwargs,
                                         prepare_hf_checkpoint, ModelSetupError)
        if self._torch is None:
            self._torch = dependency("torch")
        device = selected_device(self.config.device, self._torch)
        if self._model is None:
            transformers = dependency("transformers")
            if self.config.model.startswith(("Salesforce/", "openai/")) or __import__('pathlib').Path(self.config.model).is_dir():
                self.inference_metadata = {**prepare_hf_checkpoint(self.config), "selected_device": device}
            try:
                processor = transformers.BlipProcessor.from_pretrained(self.config.model, use_fast=False, **hf_kwargs(self.config))
                model = transformers.BlipForConditionalGeneration.from_pretrained(self.config.model, **hf_kwargs(self.config))
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                raise ModelSetupError(f"Cannot load {self.config.model}@{self.config.revision}: {exc}. Run download-models first; check cache/offline settings and inference dependencies.") from exc
            self._processor, self._model = processor, model
        self._model.to(device)
        self._model.eval()
        self._device = device

    def generate(self, image: ImageData) -> CaptionResult:
        if not isinstance(image, ImageData):
            raise InvalidImageError("BLIPCaptionBackend expects ImageData")
        self._load()
        inputs = self._processor(images=image.copy_rgb(), return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, num_beams=1,
                                          max_new_tokens=self.config.max_new_tokens)
        try:
            if len(output) != 1:
                raise InvalidCaptionOutputError("Expected exactly one caption sequence")
            text = self._processor.decode(output[0], skip_special_tokens=True)
            if not isinstance(text, str):
                raise InvalidCaptionOutputError("Decoded caption must be a string")
        except (TypeError, IndexError) as exc:
            raise InvalidCaptionOutputError("Invalid caption sequence output") from exc
        return CaptionResult(text, self.config.model, self.config.revision)
