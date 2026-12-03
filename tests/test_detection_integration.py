"""Opt-in smoke test with local weights; never downloads them during pytest."""
import os
from pathlib import Path

import pytest
from PIL import Image

from vocabulary_ranking.config import DetectorConfig
from vocabulary_ranking.models import DetectedObject
from vocabulary_ranking.vision.detection import YOLOObjectDetector
from vocabulary_ranking.vision.preprocessing import load_image


@pytest.mark.integration
def test_yolo_with_local_weights(tmp_path):
    configured = os.environ.get("YOLO_SMOKE_MODEL")
    if not configured:
        pytest.skip("Set YOLO_SMOKE_MODEL to a local detection .pt file to opt in")
    weights = Path(configured)
    assert weights.is_file(), "YOLO_SMOKE_MODEL must point to existing local weights"
    pytest.importorskip("ultralytics")
    image_path = tmp_path / "synthetic.png"
    Image.new("RGB", (64, 48), "white").save(image_path)
    objects = YOLOObjectDetector(DetectorConfig(model=str(weights.resolve()), device="cpu")).detect(load_image(image_path))
    assert isinstance(objects, list)
    assert all(isinstance(obj, DetectedObject) for obj in objects)
