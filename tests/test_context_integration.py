"""Local-only BLIP smoke test; no automatic model downloads."""
import os
from pathlib import Path

import pytest
from PIL import Image

from vocabulary_ranking.config import ContextConfig
from vocabulary_ranking.context.analyzer import CaptionContextAnalyzer
from vocabulary_ranking.models import SceneContext
from vocabulary_ranking.vision.preprocessing import load_image


@pytest.mark.integration
def test_blip_local_snapshot(tmp_path):
    configured = os.environ.get("BLIP_SMOKE_MODEL")
    if not configured:
        pytest.skip("Set BLIP_SMOKE_MODEL to a complete local BLIP snapshot directory")
    model_path = Path(configured)
    assert model_path.is_dir(), "BLIP_SMOKE_MODEL must be an existing model directory"
    pytest.importorskip("transformers")
    pytest.importorskip("torch")
    path = tmp_path / "synthetic.png"
    Image.new("RGB", (64, 48), "white").save(path)
    config = ContextConfig(model=str(model_path.resolve()), local_files_only=True, device="cpu")
    analyzer = CaptionContextAnalyzer(config)
    image = load_image(path)
    first = analyzer.analyze(image, [])
    second = analyzer.analyze(image, [])
    assert isinstance(first, SceneContext)
    assert first.caption
    assert first == second
    assert any(e.source == "caption" for e in first.provenance)
