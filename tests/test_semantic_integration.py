"""Opt-in CLIP smoke with an existing local snapshot only."""
import os
from pathlib import Path

from PIL import Image
import pytest

from vocabulary_ranking.config import SemanticRelevanceConfig
from vocabulary_ranking.criteria.semantic import SemanticRelevanceScorer
from vocabulary_ranking.models import VocabularyCandidate
from vocabulary_ranking.vision.preprocessing import load_image


@pytest.mark.integration
def test_clip_local_cpu(tmp_path):
    configured = os.environ.get("CLIP_SMOKE_MODEL")
    if not configured:
        pytest.skip("Set CLIP_SMOKE_MODEL to a complete local CLIP snapshot")
    path = Path(configured)
    assert path.is_dir(), "CLIP_SMOKE_MODEL must be an existing directory"
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    image_path = tmp_path / "synthetic.png"
    Image.new("RGB", (64, 48), "red").save(image_path)
    scorer = SemanticRelevanceScorer(SemanticRelevanceConfig(
        model=str(path.resolve()), local_files_only=True, device="cpu",
        image_cache_size=0, text_cache_size=0))
    image = load_image(image_path)
    candidates = [VocabularyCandidate("red"), VocabularyCandidate("cup")]
    first = scorer.score_batch(candidates, image)
    second = scorer.score_batch(candidates, image)
    assert len(first) == 2
    assert all(0 <= score <= 1 for score in first)
    assert second == pytest.approx(first, abs=1e-7)
