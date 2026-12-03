from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

from PIL import Image
import pytest

from vocabulary_ranking.config import DetectorConfig
from vocabulary_ranking.models import DetectedObject
from vocabulary_ranking.vision.aggregation import aggregate_by_label
from vocabulary_ranking.vision.detection import (
    InvalidDetectionOutputError, YOLOObjectDetector, resolve_device,
)
from vocabulary_ranking.vision.errors import InvalidImageError
from vocabulary_ranking.vision.image import ImageData


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


@pytest.fixture
def image():
    return ImageData(Image.new("RGB", (100, 50)), Path("input.png"), "PNG")


def output(coordinates=None, confidences=None, classes=None):
    return [SimpleNamespace(
        orig_shape=(50, 100), names={0: "person", 1: "dog"},
        boxes=SimpleNamespace(
            xyxy=FakeTensor(coordinates if coordinates is not None else [[10, 5, 50, 25], [60, 10, 90, 40], [0, 0, 20, 10]]),
            conf=FakeTensor(confidences if confidences is not None else [0.9, 0.8, 0.7]),
            cls=FakeTensor(classes if classes is not None else [0, 0, 1]),
        ),
    )]


def detector(results, **kwargs):
    model = Mock()
    model.predict.return_value = results
    return YOLOObjectDetector(model=model, cuda_status=lambda: (False, 0), **kwargs), model


def test_api_and_conversion(image):
    adapter, model = detector(output())
    objects = adapter.detect(image)
    assert all(isinstance(obj, DetectedObject) for obj in objects)
    assert [obj.label for obj in objects] == ["person", "person", "dog"]
    assert objects[0].bbox == pytest.approx((0.1, 0.1, 0.5, 0.5))
    assert objects[0].area_ratio == pytest.approx(0.16)
    assert objects[0].center == pytest.approx((0.3, 0.3))
    kwargs = model.predict.call_args.kwargs
    assert kwargs["conf"] == 0.25
    assert kwargs["device"] == "cpu"
    assert kwargs["stream"] is False
    assert kwargs["source"] is not image.rgb
    assert kwargs["source"].size == image.rgb.size


def test_empty_detections(image):
    adapter, _ = detector(output([], [], []))
    assert adapter.detect(image) == []
    assert aggregate_by_label([]) == {}


def test_threshold(image):
    adapter, _ = detector(output(), config=DetectorConfig(confidence_threshold=0.8))
    assert [obj.confidence for obj in adapter.detect(image)] == [0.9, 0.8]


def test_aggregation_preserves_instances_and_spatial_data(image):
    adapter, _ = detector(output())
    objects = adapter.detect(image)
    summary = aggregate_by_label(objects)
    people = summary["person"]
    assert people.instance_count == 2
    assert people.max_confidence == 0.9
    assert people.total_area_ratio == pytest.approx(0.34)
    assert people.max_area_ratio == pytest.approx(0.18)
    assert people.bboxes == (objects[0].bbox, objects[1].bbox)
    assert people.centers == (objects[0].center, objects[1].center)
    assert summary["dog"].instance_count == 1


def test_total_area_is_not_union():
    obj = DetectedObject("person", 1, (0, 0, 1, 1), 1)
    assert aggregate_by_label([obj, obj])["person"].total_area_ratio == 2


@pytest.mark.parametrize("results", [None, [], [None], output() * 2])
def test_invalid_result_container(image, results):
    adapter, _ = detector(results)
    with pytest.raises(InvalidDetectionOutputError):
        adapter.detect(image)


@pytest.mark.parametrize("field, value", [
    ("xyxy", [[10, 5, 50]]),
    ("xyxy", [[50, 5, 10, 25]]),
    ("xyxy", [[-1, 0, 50, 25]]),
    ("xyxy", [[0, 0, 101, 25]]),
    ("xyxy", [[0, 0, float("nan"), 25]]),
    ("conf", [float("nan")]), ("conf", [1.1]),
    ("cls", [0.5]), ("cls", [-1]), ("cls", [float("inf")]), ("cls", [9]),
])
def test_invalid_detection_values(image, field, value):
    results = output([[10, 5, 50, 25]], [0.9], [0])
    setattr(results[0].boxes, field, FakeTensor(value))
    adapter, _ = detector(results)
    with pytest.raises(InvalidDetectionOutputError):
        adapter.detect(image)


@pytest.mark.parametrize("field, value", [
    ("boxes", None), ("orig_shape", (1, 1)), ("names", {0: ""}),
])
def test_invalid_result_metadata(image, field, value):
    results = output()
    setattr(results[0], field, value)
    adapter, _ = detector(results)
    with pytest.raises(InvalidDetectionOutputError):
        adapter.detect(image)


def test_mismatched_lengths(image):
    adapter, _ = detector(output(confidences=[0.9]))
    with pytest.raises(InvalidDetectionOutputError):
        adapter.detect(image)


@pytest.mark.parametrize("value", [None, "input.png", Image.new("RGB", (2, 2))])
def test_invalid_input(value):
    adapter, model = detector(output())
    with pytest.raises(InvalidImageError):
        adapter.detect(value)
    model.predict.assert_not_called()


@pytest.mark.parametrize("configured, available, count, expected", [
    ("auto", False, 0, "cpu"), ("auto", True, 1, "cuda:0"),
    ("cpu", True, 1, "cpu"), ("cuda", True, 1, "cuda:0"),
    ("cuda", False, 0, "cpu"), ("cuda:1", True, 2, "cuda:1"),
    ("cuda:2", True, 1, "cpu"),
])
def test_device_resolution(configured, available, count, expected):
    assert resolve_device(configured, available, count) == expected


def test_cuda_configuration_reaches_predict(image):
    model = Mock()
    model.predict.return_value = output()
    adapter = YOLOObjectDetector(DetectorConfig(device="cuda:1"), model=model,
                                 cuda_status=lambda: (True, 2))
    adapter.detect(image)
    assert model.predict.call_args.kwargs["device"] == "cuda:1"


def test_cpu_skips_cuda_probe(image):
    model = Mock()
    model.predict.return_value = output()
    probe = Mock(side_effect=AssertionError("CPU should not probe CUDA"))
    YOLOObjectDetector(DetectorConfig(device="cpu"), model=model, cuda_status=probe).detect(image)
    probe.assert_not_called()


def test_lazy_model_loaded_once(image, monkeypatch, tmp_path):
    model = Mock()
    model.predict.return_value = output()
    constructor = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=constructor))
    checkpoint = tmp_path / "local.pt"
    checkpoint.write_bytes(b"mock checkpoint")
    adapter = YOLOObjectDetector(DetectorConfig(model=str(checkpoint), device="cpu"))
    constructor.assert_not_called()
    adapter.detect(image)
    adapter.detect(image)
    constructor.assert_called_once_with(str(checkpoint), task="detect")
    assert model.predict.call_count == 2


def test_config_file():
    assert DetectorConfig.from_json(Path(__file__).parents[1] / "configs/detector.json") == DetectorConfig()


@pytest.mark.parametrize("kwargs", [
    {"model": ""}, {"model": "  "}, {"confidence_threshold": -0.1},
    {"confidence_threshold": 1.1}, {"confidence_threshold": float("nan")},
    {"confidence_threshold": True}, {"device": "mps"}, {"device": "cuda:-1"},
    {"device": "cuda:"}, {"device": 0},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DetectorConfig(**kwargs)


def test_existing_pipeline_accepts_yolo_adapter(tmp_path):
    from vocabulary_ranking.config import RankingConfig
    from vocabulary_ranking.models import SceneContext, VocabularyCandidate
    from vocabulary_ranking.pipeline.service import VocabularyRankingPipeline
    from vocabulary_ranking.ranking.normalization import UnitIntervalNormalizer
    from vocabulary_ranking.vision.preprocessing import PillowImagePreprocessor

    path = tmp_path / "image.png"
    Image.new("RGB", (100, 50)).save(path)
    adapter, _ = detector(output())
    seen = []

    def analyze(prepared, objects):
        assert isinstance(prepared, ImageData)
        seen.extend(objects)
        return SceneContext()

    pipeline = VocabularyRankingPipeline(
        PillowImagePreprocessor(), adapter, SimpleNamespace(analyze=analyze),
        SimpleNamespace(generate=lambda objects, context: [VocabularyCandidate("person")]),
        SimpleNamespace(score=lambda *args: dict.fromkeys(
            ("visual", "semantic", "cefr", "educational", "context"), 0.5)),
        UnitIntervalNormalizer(),
    )
    assert pipeline.run(path, RankingConfig("A1", 1))[0].word == "person"
    assert [obj.label for obj in seen] == ["person", "person", "dog"]
