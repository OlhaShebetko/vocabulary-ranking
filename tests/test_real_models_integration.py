"""Opt-in real three-model smoke; cached weights only, no download in pytest."""
import os
from math import isfinite
import pytest
from vocabulary_ranking.inference.commands import smoke_test_models


@pytest.mark.integration
def test_all_real_models_cpu():
    image = os.environ.get("REAL_MODEL_SMOKE_IMAGE")
    if not image:
        pytest.skip("Set REAL_MODEL_SMOKE_IMAGE and VOCABULARY_MODEL_CACHE after download-models")
    result = smoke_test_models(image, device="cpu", local_files_only=True)
    assert result["caption"]
    assert len(result["clip"]) == 4
    for row in result["clip"]:
        assert isfinite(row["clip_similarity"])
        assert 0 <= row["final_score"] <= 1
    for record in result["inference"]["models"].values():
        assert record["selected_device"] == "cpu"
        assert record["weights_sha256"]


@pytest.mark.integration
def test_real_pipeline_matrix_checkpoint_roundtrip(tmp_path):
    """Real models + all five criteria; second request must avoid model inference."""
    image = os.environ.get('REAL_MODEL_SMOKE_IMAGE')
    if not image:
        pytest.skip('Set REAL_MODEL_SMOKE_IMAGE and VOCABULARY_MODEL_CACHE')
    from pathlib import Path
    from unittest.mock import Mock
    from vocabulary_ranking.datasets import ExperimentConfig
    from vocabulary_ranking.config import DetectorConfig, ContextConfig, SemanticRelevanceConfig
    from vocabulary_ranking.evaluation.checkpoints import InferenceCheckpoints, file_hash
    fixtures = Path(__file__).parent/'fixtures'
    config = ExperimentConfig(fixtures/'cefr_lexicon.csv',fixtures/'lexical_statistics.csv',
        detector=DetectorConfig(device='cpu',local_files_only=True),
        context=ContextConfig(device='cpu',local_files_only=True),
        semantic=SemanticRelevanceConfig(device='cpu',local_files_only=True))
    pipeline = config.build_pipeline()
    original = Mock(wraps=pipeline.rank_vocabulary)
    pipeline.rank_vocabulary = original
    path = Path(image).resolve()
    cache = InferenceCheckpoints(tmp_path/'checkpoints',{'image_sha256':{str(path):file_hash(path)}})
    cache.attach(pipeline)
    first = pipeline.rank_vocabulary(path,'B1',5)
    second = pipeline.rank_vocabulary(path,'B1',5)
    assert original.call_count == 1
    assert first.criterion_matrix.as_values(normalized=True) == second.criterion_matrix.as_values(normalized=True)
    assert cache.computed == cache.reused == 1
