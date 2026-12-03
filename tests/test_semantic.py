from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

from PIL import Image
import pytest

from vocabulary_ranking.config import SemanticRelevanceConfig
from vocabulary_ranking.criteria.semantic import (
    CLIPEmbeddingBackend, InvalidEmbeddingError, SemanticRelevanceScorer,
    cosine_to_score, normalize_embedding,
)
from vocabulary_ranking.models import CEFRLevel, SceneContext, VocabularyCandidate
from vocabulary_ranking.vision.image import ImageData
from vocabulary_ranking.vision.errors import InvalidImageError


@pytest.fixture
def image():
    return ImageData(Image.new("RGB", (4, 3), "red"), Path("image.png"), "PNG")


def candidates(*words):
    return [VocabularyCandidate(w) for w in words]


def backend():
    result = Mock()
    result.encode_image.return_value = [3, 0]
    vectors = {"cup": [5, 0], "dog": [0, 2], "cat": [-2, 0]}
    result.encode_text.side_effect = lambda prompts: [vectors[p.split()[-1]] for p in prompts]
    return result


def test_batch_normalization_and_bounds(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(backend=fake)
    assert scorer.score_batch(candidates("cup", "dog", "cat", "cup"), image) == [1, 0.5, 0, 1]
    fake.encode_image.assert_called_once_with(image)
    fake.encode_text.assert_called_once_with(["a photo of cup", "a photo of dog", "a photo of cat"])


def test_empty_candidates_does_not_load_or_encode(image):
    fake = backend()
    assert SemanticRelevanceScorer(backend=fake).score_batch([], image) == []
    fake.encode_image.assert_not_called()
    fake.encode_text.assert_not_called()


def test_cache_and_clear(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(backend=fake)
    first = scorer.score_batch(candidates("cup", "dog"), image)
    assert scorer.score_batch(candidates("cup", "dog"), image) == first
    assert fake.encode_image.call_count == fake.encode_text.call_count == 1
    scorer.score_batch(candidates("cup", "cat"), image)
    fake.encode_text.assert_called_with(["a photo of cat"])
    scorer.clear_cache()
    scorer.score_batch(candidates("cup"), image)
    assert fake.encode_image.call_count == 2


def test_changed_pixels_invalidate_image_cache(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(backend=fake)
    scorer.score_batch(candidates("cup"), image)
    image.rgb.putpixel((0, 0), (0, 0, 0))
    scorer.score_batch(candidates("cup"), image)
    assert fake.encode_image.call_count == 2
    assert fake.encode_text.call_count == 1


def test_lru_eviction(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(SemanticRelevanceConfig(image_cache_size=1, text_cache_size=1), backend=fake)
    scorer.score_batch(candidates("cup"), image)
    other = ImageData(Image.new("RGB", (4, 3), "blue"), Path("other.png"), "PNG")
    scorer.score_batch(candidates("dog"), other)
    scorer.score_batch(candidates("cup"), image)
    assert fake.encode_image.call_count == fake.encode_text.call_count == 3


def test_disabled_cache_still_encodes_image_once_per_batch(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(SemanticRelevanceConfig(image_cache_size=0, text_cache_size=0), backend=fake)
    for _ in range(2):
        scorer.score_batch(candidates("cup", "dog", "cat"), image)
    assert fake.encode_image.call_count == fake.encode_text.call_count == 2


def test_chunked_text_batch(image):
    fake = backend()
    scorer = SemanticRelevanceScorer(SemanticRelevanceConfig(text_batch_size=2), backend=fake)
    assert scorer.score_batch(candidates("cup", "dog", "cat"), image) == [1, 0.5, 0]
    assert fake.encode_text.call_count == 2
    assert fake.encode_image.call_count == 1


def test_raw_prompt_and_cache_isolation(image):
    fake = backend()
    SemanticRelevanceScorer(SemanticRelevanceConfig(prompt_template="{word}"), backend=fake).score_batch(candidates("cup"), image)
    fake.encode_text.assert_called_with(["cup"])
    SemanticRelevanceScorer(backend=fake).score_batch(candidates("cup"), image)
    assert fake.encode_image.call_count == 2


def test_criterion_adapter_is_independent_of_detector_context(image):
    scorer = SemanticRelevanceScorer(backend=backend())
    assert scorer.score(VocabularyCandidate("cup"), image, [], SceneContext(), CEFRLevel.A1) == 1


@pytest.mark.parametrize("vector", [[], [0, 0], [float("nan"), 1], [float("inf")], [True], ["x"], None])
def test_invalid_embeddings(vector):
    with pytest.raises(InvalidEmbeddingError):
        normalize_embedding(vector)


def test_l2_normalization():
    assert normalize_embedding([3, 4]) == pytest.approx((0.6, 0.8))


@pytest.mark.parametrize("cosine", [-1.00000001, -1, -0.5, 0, 0.5, 1, 1.00000001])
def test_output_bounds(cosine):
    assert 0 <= cosine_to_score(cosine) <= 1


@pytest.mark.parametrize("rows", [[], [[1, 0], [1, 0]], [[1]], [[0, 0]]])
def test_malformed_backend_rows(image, rows):
    fake = backend()
    fake.encode_text.side_effect = None
    fake.encode_text.return_value = rows
    with pytest.raises(InvalidEmbeddingError):
        SemanticRelevanceScorer(backend=fake).score_batch(candidates("cup"), image)


def test_invalid_input(image):
    scorer = SemanticRelevanceScorer(backend=backend())
    with pytest.raises(InvalidImageError):
        scorer.score_batch(candidates("cup"), "image.png")
    with pytest.raises(ValueError):
        scorer.score_batch(["cup"], image)


class Inputs(dict):
    def to(self, device):
        self.device = device
        return self


class Features:
    def __init__(self, rows):
        self.rows = rows

    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def tolist(self): return self.rows


def test_transformers_api_cpu_eval_and_determinism(image, monkeypatch):
    monkeypatch.delenv("VOCABULARY_MODEL_CACHE", raising=False)
    inputs = Inputs(pixel_values="tensor")
    processor = Mock(return_value=inputs)
    model = Mock()
    model.get_image_features.return_value = Features([[1, 0]])
    model.get_text_features.return_value = Features([[1, 0], [0, 1]])
    processor_cls = SimpleNamespace(from_pretrained=Mock(return_value=processor))
    model_cls = SimpleNamespace(from_pretrained=Mock(return_value=model))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(CLIPProcessor=processor_cls, CLIPModel=model_cls))
    runtime = SimpleNamespace(inference_mode=Mock(side_effect=nullcontext),
                             cuda=SimpleNamespace(is_available=Mock(side_effect=AssertionError("CPU"))))
    config = SemanticRelevanceConfig(model="local", revision="commit", local_files_only=True, device="cpu",
                                     image_cache_size=0, text_cache_size=0)
    adapter = CLIPEmbeddingBackend(config, torch_module=runtime)
    scorer = SemanticRelevanceScorer(config, backend=adapter)
    model_cls.from_pretrained.assert_not_called()
    first = scorer.score_batch(candidates("cup", "dog"), image)
    assert scorer.score_batch(candidates("cup", "dog"), image) == first == [1, 0.5]
    model_cls.from_pretrained.assert_called_once_with("local", revision="commit", local_files_only=True)
    processor_cls.from_pretrained.assert_called_once_with("local", use_fast=False, revision="commit", local_files_only=True)
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once()
    assert runtime.inference_mode.call_count == 4
    assert inputs.device == "cpu"
    assert processor.call_args.kwargs["text"] == ["a photo of cup", "a photo of dog"]
    assert processor.call_args.kwargs["padding"] is True


@pytest.mark.parametrize("kwargs", [{"prompt_template": "{other}"}, {"prompt_template": "photo"},
    {"prompt_template": "{word"}, {"text_batch_size": 0}, {"text_cache_size": -1},
    {"image_cache_size": True}, {"device": "mps"}, {"revision": ""}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SemanticRelevanceConfig(**kwargs)


def test_config_file():
    assert SemanticRelevanceConfig.from_json(Path(__file__).parents[1]/"configs/semantic_relevance.json") == SemanticRelevanceConfig()


def test_semantic_breakdown_retains_cosine_and_prompt(image):
    scorer = SemanticRelevanceScorer(backend=backend())
    result = scorer.evaluate_batch(candidates("cup","dog","cat"),image)
    assert [row.clip_similarity for row in result] == [1,0,-1]
    assert [row.final_score for row in result] == [1,0.5,0]
    assert result[0].prompt == "a photo of cup"
