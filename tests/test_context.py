from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

from PIL import Image
import pytest

from vocabulary_ranking.config import ContextConfig, RankingConfig
from vocabulary_ranking.context.analyzer import CaptionContextAnalyzer
from vocabulary_ranking.context.captioning import BLIPCaptionBackend, CaptionResult, InvalidCaptionOutputError
from vocabulary_ranking.context.extraction import RuleBasedContextExtractor, normalize_caption
from vocabulary_ranking.models import ContextEvidence, DetectedObject, SceneContext, VocabularyCandidate
from vocabulary_ranking.pipeline.service import VocabularyRankingPipeline
from vocabulary_ranking.ranking.normalization import UnitIntervalNormalizer
from vocabulary_ranking.vision.errors import InvalidImageError
from vocabulary_ranking.vision.image import ImageData
from vocabulary_ranking.vision.preprocessing import PillowImagePreprocessor


@pytest.fixture
def image():
    return ImageData(Image.new("RGB", (6, 4), "red"), Path("image.png"), "PNG")


@pytest.fixture
def objects():
    return [DetectedObject("person", 0.8, (0, 0, 0.5, 1), 0.5),
            DetectedObject("person", 0.9, (0.5, 0, 1, 1), 0.5)]


def caption(text):
    return CaptionResult(text, "test-model", "pinned-revision")


def test_normalization():
    assert normalize_caption("  Ａ Man\n IS   Cooking.  ") == "a man is cooking."


def test_structured_context_and_provenance(image, objects):
    backend = Mock()
    backend.generate.return_value = caption(" A man is cooking in a kitchen with a red pan. ")
    result = CaptionContextAnalyzer(backend=backend).analyze(image, objects)
    assert result.scene_labels == ("kitchen",)
    assert result.actions == ("cooking",)
    assert result.attributes == ("red",)
    assert result.roles == ()
    assert result.related_concepts == ("person", "kitchen", "cooking", "red")
    assert result.caption == "a man is cooking in a kitchen with a red pan."
    assert {e.source for e in result.provenance} == {"detector", "caption", "derived_context"}
    detector_evidence = [e for e in result.provenance if e.source == "detector"]
    assert len(detector_evidence) == 2
    assert [e.confidence for e in detector_evidence] == [0.8, 0.9]
    assert all(e.confidence is None for e in result.provenance if e.source != "detector")
    assert "test-model" in result.provenance[0].detail
    backend.generate.assert_called_once_with(image)


@pytest.mark.parametrize("text", ["", " \n ", "an unidentified shape", "a man with a pan"])
def test_unknown_categories_are_empty(text):
    context = RuleBasedContextExtractor().extract(caption(text), [])
    assert context.scene_labels == context.roles == context.actions == context.attributes == ()
    assert context.related_concepts == ()
    assert context.caption == (normalize_caption(text) or None)


@pytest.mark.parametrize("text", ["a man is not cooking in a kitchen", "maybe a man is cooking in a kitchen", "a man might be cooking in a kitchen"])
def test_negation_and_uncertainty(text):
    result = RuleBasedContextExtractor().extract(caption(text), [])
    assert result.actions == result.scene_labels == ()


def test_no_substring_matches():
    result = RuleBasedContextExtractor().extract(caption("a man is walking in a parking lot with a blueprint"), [])
    assert result.actions == ("walking",)
    assert result.scene_labels == result.attributes == ()


def test_detector_only_does_not_invent_scene_or_role(objects):
    result = RuleBasedContextExtractor().extract(caption(""), objects)
    assert result.caption is None
    assert result.related_concepts == ("person",)
    assert result.roles == result.scene_labels == ()
    assert all(e.source == "detector" for e in result.provenance)


def test_caption_confidence_when_available():
    result = RuleBasedContextExtractor().extract(CaptionResult("a person", "model", "revision", 0.6), [])
    assert result.provenance[0].confidence == 0.6


@pytest.mark.parametrize("value", [None, 12, []])
def test_invalid_caption(value):
    with pytest.raises(InvalidCaptionOutputError):
        normalize_caption(value)


def test_invalid_analyzer_input(image):
    backend = Mock()
    analyzer = CaptionContextAnalyzer(backend=backend)
    with pytest.raises(InvalidImageError):
        analyzer.analyze("image.png", [])
    with pytest.raises(ValueError):
        analyzer.analyze(image, ["person"])
    backend.generate.assert_not_called()


class Inputs(dict):
    def to(self, device):
        self.device = device
        return self


def fake_runtime(available=False, count=0):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: count),
                           inference_mode=Mock(side_effect=nullcontext))


def backend_components():
    inputs = Inputs(pixel_values="tensor")
    processor = Mock(return_value=inputs)
    processor.decode.return_value = "a man is standing"
    model = Mock()
    model.generate.return_value = [[1, 2, 3]]
    return processor, model, inputs


def test_blip_official_api_and_cached_initialization(image, monkeypatch):
    monkeypatch.delenv("VOCABULARY_MODEL_CACHE", raising=False)
    processor, model, inputs = backend_components()
    processor_cls = SimpleNamespace(from_pretrained=Mock(return_value=processor))
    model_cls = SimpleNamespace(from_pretrained=Mock(return_value=model))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        BlipProcessor=processor_cls, BlipForConditionalGeneration=model_cls))
    runtime = fake_runtime()
    config = ContextConfig(model="local-model", revision="commit", local_files_only=True, device="cpu")
    backend = BLIPCaptionBackend(config, torch_module=runtime)
    model_cls.from_pretrained.assert_not_called()
    result = backend.generate(image)
    backend.generate(image)
    expected = dict(revision="commit", local_files_only=True)
    processor_cls.from_pretrained.assert_called_once_with("local-model", use_fast=False, **expected)
    model_cls.from_pretrained.assert_called_once_with("local-model", **expected)
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once()
    model.generate.assert_called_with(pixel_values="tensor", do_sample=False, num_beams=1, max_new_tokens=40)
    processor.decode.assert_called_with([1, 2, 3], skip_special_tokens=True)
    assert inputs.device == "cpu"
    assert runtime.inference_mode.call_count == 2
    assert result == CaptionResult("a man is standing", "local-model", "commit")
    assert processor.call_args.kwargs["images"] is not image.rgb
    assert image.rgb.size == (6, 4)


@pytest.mark.parametrize("device, available, count, expected", [
    ("cpu", True, 1, "cpu"), ("auto", True, 1, "cuda:0"),
    ("cuda:1", True, 2, "cuda:1"), ("cuda:1", True, 1, "cpu"),
    ("cuda", False, 0, "cpu"),
])
def test_caption_device(image, device, available, count, expected):
    processor, model, _ = backend_components()
    backend = BLIPCaptionBackend(ContextConfig(device=device), processor=processor, model=model,
                                 torch_module=fake_runtime(available, count))
    backend.generate(image)
    model.to.assert_called_once_with(expected)


@pytest.mark.parametrize("output", [None, [], [[1], [2]]])
def test_invalid_model_output(image, output):
    processor, model, _ = backend_components()
    model.generate.return_value = output
    backend = BLIPCaptionBackend(processor=processor, model=model, torch_module=fake_runtime())
    with pytest.raises(InvalidCaptionOutputError):
        backend.generate(image)


def test_invalid_decoded_text(image):
    processor, model, _ = backend_components()
    processor.decode.return_value = None
    backend = BLIPCaptionBackend(processor=processor, model=model, torch_module=fake_runtime())
    with pytest.raises(InvalidCaptionOutputError):
        backend.generate(image)


def test_partial_injection():
    with pytest.raises(ValueError):
        BLIPCaptionBackend(model=Mock())


@pytest.mark.parametrize("kwargs", [{"model": ""}, {"revision": ""}, {"device": "mps"},
    {"max_new_tokens": 0}, {"max_new_tokens": True}, {"max_new_tokens": 1.5}, {"local_files_only": "yes"}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ContextConfig(**kwargs)


def test_context_config_json():
    assert ContextConfig.from_json(Path(__file__).parents[1] / "configs/context.json") == ContextConfig()


@pytest.mark.parametrize("kwargs", [{"category": "unknown"}, {"source": "llm"},
                                      {"value": ""}, {"confidence": 1.1}])
def test_invalid_evidence(kwargs):
    values = dict(category="actions", value="cooking", source="derived_context")
    values.update(kwargs)
    with pytest.raises(ValueError):
        ContextEvidence(**values)


def test_existing_scene_context_remains_compatible():
    assert SceneContext().provenance == ()
    assert SceneContext(caption="a person").caption == "a person"


def test_pipeline_with_context_adapter(tmp_path, objects):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    backend = Mock()
    backend.generate.return_value = caption("a person is standing in a kitchen")
    seen = []

    def generate(objects, context):
        seen.append(context)
        return [VocabularyCandidate("person")]

    pipeline = VocabularyRankingPipeline(
        PillowImagePreprocessor(), SimpleNamespace(detect=lambda image: objects),
        CaptionContextAnalyzer(backend=backend), SimpleNamespace(generate=generate),
        SimpleNamespace(score=lambda *args: dict.fromkeys(
            ("visual", "semantic", "cefr", "educational", "context"), 0.5)),
        UnitIntervalNormalizer())
    assert pipeline.run(path, RankingConfig("A1", 1))[0].word == "person"
    assert seen[0].scene_labels == ("kitchen",)
    assert seen[0].actions == ("standing",)


def test_common_caption_without_copula():
    context = RuleBasedContextExtractor().extract(caption("a man cooking in a kitchen"), [])
    assert context.actions == ("cooking",)
    assert context.roles == ()


def test_backend_and_extractor_can_be_replaced(image):
    backend = Mock()
    backend.generate.return_value = caption("arbitrary vlm output")
    extractor = Mock()
    extractor.extract.return_value = SceneContext(scene_labels=("custom",))
    result = CaptionContextAnalyzer(backend=backend, extractor=extractor).analyze(image, [])
    assert result.scene_labels == ("custom",)
    extractor.extract.assert_called_once_with(backend.generate.return_value, [])
