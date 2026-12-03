"""CLIP image/text compatibility; independent of detector and visual criterion."""
from collections import OrderedDict
from collections.abc import Sequence
from hashlib import sha256
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real
from typing import Protocol

from ..config import SemanticRelevanceConfig
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate
from ..vision.errors import InvalidImageError
from ..vision.image import ImageData


class InvalidEmbeddingError(ValueError):
    """Embedding output is malformed, nonfinite, zero, or dimensionally inconsistent."""


@dataclass(frozen=True)
class SemanticRelevanceResult:
    clip_similarity: float
    final_score: float
    prompt: str


class SemanticEmbeddingBackend(Protocol):
    def encode_image(self, image: ImageData) -> Sequence[float]: ...
    def encode_text(self, prompts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def normalize_embedding(vector: Sequence[float]) -> tuple[float, ...]:
    """L2-normalize a nonzero finite vector; reject undefined cosine inputs."""
    try:
        if not vector or any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in vector):
            raise InvalidEmbeddingError("Embedding must be a nonempty finite numeric vector")
        norm = hypot(*vector)
        if norm == 0 or not isfinite(norm):
            raise InvalidEmbeddingError("Embedding norm must be finite and nonzero")
        return tuple(v / norm for v in vector)
    except TypeError as exc:
        raise InvalidEmbeddingError("Embedding must be a numeric vector") from exc


def cosine_to_score(cosine: float) -> float:
    """C_sem = (clip(cosine, -1, 1) + 1)/2: -1→0, 0→0.5, 1→1.

    This fixed affine calibration is independent of the candidate set, unlike
    softmax or per-batch min-max. It is compatibility, not a probability.
    """
    if not isfinite(cosine):
        raise InvalidEmbeddingError("Cosine must be finite")
    return (min(1.0, max(-1.0, cosine)) + 1.0) / 2.0


class CLIPEmbeddingBackend:
    """Official Transformers CLIP API (v4), lazy loading and eval/inference mode."""

    def __init__(self, config: SemanticRelevanceConfig, *, processor: object | None = None,
                 model: object | None = None, torch_module: object | None = None) -> None:
        if (processor is None) != (model is None):
            raise ValueError("Inject processor and model together")
        self.config = config
        self._processor, self._model, self._torch = processor, model, torch_module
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
                processor = transformers.CLIPProcessor.from_pretrained(self.config.model, use_fast=False, **hf_kwargs(self.config))
                model = transformers.CLIPModel.from_pretrained(self.config.model, **hf_kwargs(self.config))
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                raise ModelSetupError(f"Cannot load {self.config.model}@{self.config.revision}: {exc}. Run download-models first; check cache/offline settings and inference dependencies.") from exc
            self._processor, self._model = processor, model
        self._model.to(device)
        self._model.eval()
        self._device = device

    @staticmethod
    def _rows(features: object) -> list:
        try:
            rows = features.detach().float().cpu().tolist()
            if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
                raise InvalidEmbeddingError("Expected a 2D feature tensor")
            return rows
        except (AttributeError, TypeError) as exc:
            raise InvalidEmbeddingError("Expected a feature tensor") from exc

    def encode_image(self, image: ImageData) -> Sequence[float]:
        self._load()
        inputs = self._processor(images=image.copy_rgb(), return_tensors="pt").to(self._device)
        with self._torch.inference_mode():
            rows = self._rows(self._model.get_image_features(**inputs))
        if len(rows) != 1:
            raise InvalidEmbeddingError("Expected one image embedding")
        return rows[0]

    def encode_text(self, prompts: Sequence[str]) -> Sequence[Sequence[float]]:
        if not prompts:
            return []
        self._load()
        inputs = self._processor(text=list(prompts), return_tensors="pt", padding=True,
                                  truncation=True).to(self._device)
        with self._torch.inference_mode():
            return self._rows(self._model.get_text_features(**inputs))


class SemanticRelevanceScorer:
    """Compute cosine between L2-normalized CLIP image and prompted text features.

    score_batch returns values aligned with input candidates (including repeats).
    Each call encodes the image at most once and batches missing text prompts.
    Bounded instance-local LRU caches store immutable normalized tuples. Image
    keys include current RGB pixel content and dimensions, so changing a mutable
    Pillow image invalidates reuse even if its path/identity stays the same.
    Text keys are exact rendered prompts. Model/config/backend are fixed for a
    scorer's lifetime; rebuild it or clear_cache() after changing model weights.
    This cache is in-memory only and intended for sequential local inference.
    """

    def __init__(self, config: SemanticRelevanceConfig | None = None, *,
                 backend: SemanticEmbeddingBackend | None = None) -> None:
        self.config = config if config is not None else SemanticRelevanceConfig()
        self.backend = backend if backend is not None else CLIPEmbeddingBackend(self.config)
        self._images: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._texts: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    def clear_cache(self) -> None:
        self._images.clear()
        self._texts.clear()

    @staticmethod
    def _store(cache: OrderedDict, key: str, value: tuple[float, ...], capacity: int) -> None:
        if capacity == 0:
            return
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > capacity:
            cache.popitem(last=False)

    def evaluate_batch(self, candidates: Sequence[VocabularyCandidate], image: ImageData) -> list[SemanticRelevanceResult]:
        if not isinstance(image, ImageData):
            raise InvalidImageError("SemanticRelevanceScorer expects ImageData")
        if not candidates:
            return []
        if any(not isinstance(c, VocabularyCandidate) for c in candidates):
            raise ValueError("candidates must contain VocabularyCandidate instances")
        key = sha256(f"RGB:{image.width}:{image.height}:".encode() + image.rgb.tobytes()).hexdigest()
        image_vector = self._images.get(key)
        if image_vector is None:
            image_vector = normalize_embedding(self.backend.encode_image(image))
            self._store(self._images, key, image_vector, self.config.image_cache_size)
        else:
            self._images.move_to_end(key)
        prompts = [self.config.prompt_template.format(word=c.word) for c in candidates]
        vectors = {}
        missing = []
        for prompt in dict.fromkeys(prompts):
            if prompt in self._texts:
                vectors[prompt] = self._texts[prompt]
                self._texts.move_to_end(prompt)
            else:
                missing.append(prompt)
        size = self.config.text_batch_size
        for offset in range(0, len(missing), size):
            batch = missing[offset:offset+size]
            rows = self.backend.encode_text(batch)
            if len(rows) != len(batch):
                raise InvalidEmbeddingError("Text embedding count does not match prompt count")
            for prompt, row in zip(batch, rows):
                vectors[prompt] = normalize_embedding(row)
        # Validate the entire call before writing text cache entries.
        if any(len(v) != len(image_vector) for v in vectors.values()):
            raise InvalidEmbeddingError("Image/text embedding dimensions do not match")
        for prompt in missing:
            self._store(self._texts, prompt, vectors[prompt], self.config.text_cache_size)
        results = []
        for prompt in prompts:
            cosine = sum(x*y for x, y in zip(image_vector, vectors[prompt]))
            results.append(SemanticRelevanceResult(cosine, cosine_to_score(cosine), prompt))
        return results

    def score_batch(self, candidates: Sequence[VocabularyCandidate], image: ImageData) -> list[float]:
        """Scalar batch facade over the same embedding computation."""
        return [result.final_score for result in self.evaluate_batch(candidates, image)]

    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext, target_level: CEFRLevel) -> float:
        """Criterion adapter; detector/context/CEFR do not affect compatibility."""
        return self.score_batch([candidate], image)[0]
