"""End-to-end orchestration tests with local images and mocked ML inference."""
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from vocabulary_ranking.config import DetectorConfig, ContextConfig, RankingConfig
from vocabulary_ranking.cefr.provider import LocalCEFRProvider
from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider
from vocabulary_ranking.criteria.evaluator import MultiCriteriaEvaluator
from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
from vocabulary_ranking.criteria.semantic import SemanticRelevanceScorer
from vocabulary_ranking.criteria.cefr import CEFRSuitabilityScorer
from vocabulary_ranking.criteria.educational import EducationalValueScorer
from vocabulary_ranking.criteria.contextual import ContextualSuitabilityScorer
from vocabulary_ranking.context.analyzer import CaptionContextAnalyzer
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.models import DetectedObject
from vocabulary_ranking.pipeline.service import VocabularyRankingPipeline
from vocabulary_ranking.ranking.normalization import ScoreNormalizer, NormalizerNotFittedError
from vocabulary_ranking.vision.preprocessing import PillowImagePreprocessor
from vocabulary_ranking.vocabulary.generator import VocabularyCandidateGenerator


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 6), "red").save(path)
    return path


@pytest.fixture
def pipeline():
    fixture = Path(__file__).parent / "fixtures"
    detector = Mock()
    detector.config = DetectorConfig(model="mock-yolo")
    detector.detect.return_value = [DetectedObject("cup",0.9,(0.2,0.2,0.8,0.8),0.36)]
    caption = Mock()
    caption.config = ContextConfig(model="mock-blip")
    caption.generate.return_value = CaptionResult("a red cup", "mock-blip", "test")
    embeddings = Mock()
    embeddings.encode_image.return_value = [1,0]
    embeddings.encode_text.side_effect = lambda prompts: [[1,0] for _ in prompts]
    evaluator = MultiCriteriaEvaluator(VisualRelevanceScorer(), SemanticRelevanceScorer(backend=embeddings),
        CEFRSuitabilityScorer(LocalCEFRProvider(fixture/"cefr_lexicon.csv")),
        EducationalValueScorer(LocalLexicalStatisticsProvider(fixture/"lexical_statistics.csv")),
        ContextualSuitabilityScorer())
    return VocabularyRankingPipeline(PillowImagePreprocessor(), detector,
        CaptionContextAnalyzer(backend=caption),VocabularyCandidateGenerator(),evaluator,ScoreNormalizer())


def test_complete_pipeline_result_and_stage_logging(pipeline,path,caplog):
    with caplog.at_level(logging.INFO):
        result = pipeline.rank_vocabulary(path,"A1",1)
    assert result.input_metadata.image_path == path
    assert (result.input_metadata.width,result.input_metadata.height) == (8,6)
    assert result.candidate_count == 2
    assert result.scene_context.caption == "a red cup"
    assert len(result.detected_objects) == len(result.ranked_words) == 1
    assert result.ranked_words[0].word == "cup"
    assert result.ranked_words[0].rank == 1
    assert len(result.ranked_words[0].scores.as_dict()) == 5
    assert result.criterion_matrix.rows[0].normalized_scores is not None
    assert result.criterion_matrix.rows[0].breakdown is not None
    assert result.model_identifiers["detector"] == "mock-yolo"
    assert result.model_identifiers["caption"] == "mock-blip"
    assert result.model_identifiers["semantic"] == "openai/clip-vit-base-patch32"
    assert result.ranking_config.weights.as_dict() == result.component_configuration["weights"]
    assert set(result.stage_seconds) == {"load_preprocess","detect_objects","analyze_context",
        "generate_candidates","calculate_criteria","normalize","weighted_aggregation_sort","top_k","total"}
    assert all(value >= 0 for value in result.stage_seconds.values())
    assert "calculate_criteria completed" in caplog.text
    pipeline.scorer.semantic.backend.encode_image.assert_called_once()
    pipeline.scorer.semantic.backend.encode_text.assert_called_once()


def test_repeated_calls_reuse_components_and_caches(pipeline,path):
    first = pipeline.rank_vocabulary(path,"A1",99)
    second = pipeline.rank_vocabulary(path,"A1",99)
    assert first.ranked_words == second.ranked_words
    assert len(second.ranked_words) == second.candidate_count
    assert pipeline.scorer.semantic.backend.encode_image.call_count == 1
    assert pipeline.scorer.semantic.backend.encode_text.call_count == 1


def test_empty_candidates(pipeline,path):
    pipeline.generator = SimpleNamespace(generate=lambda objects,context: [])
    result = pipeline.rank_vocabulary(path,"B1",5)
    assert result.candidate_count == 0
    assert result.ranked_words == result.criterion_matrix.rows == ()
    pipeline.scorer.semantic.backend.encode_image.assert_not_called()


def test_exceptions_logged_and_not_swallowed(pipeline,path,caplog):
    error = RuntimeError("detector failed")
    pipeline.detector.detect.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        pipeline.rank_vocabulary(path,"A1",1)
    assert caught.value is error
    assert "detect_objects" in caplog.text
    pipeline.context_analyzer.backend.generate.assert_not_called()


@pytest.mark.parametrize("level,k", [("A0",1),("A1",0)])
def test_invalid_request_before_inference(pipeline,path,level,k):
    with pytest.raises(ValueError):
        pipeline.rank_vocabulary(path,level,k)
    pipeline.detector.detect.assert_not_called()


def test_missing_image(pipeline,tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.rank_vocabulary(tmp_path/"missing.png","A1",1)
    pipeline.detector.detect.assert_not_called()


def test_min_max_never_auto_fits(pipeline,path):
    pipeline.normalizer = ScoreNormalizer("min-max")
    with pytest.raises(NormalizerNotFittedError):
        pipeline.rank_vocabulary(path,"A1",1)
    assert pipeline.normalizer.fitted_ranges is None


def test_batch_run_compatibility(pipeline,path):
    result = pipeline.run(path,RankingConfig("A1",1))
    assert result[0].word == "cup"


def test_factory_wires_lazy_models_only():
    fixtures = Path(__file__).parent/"fixtures"
    pipeline = VocabularyRankingPipeline.from_local_resources(fixtures/"cefr_lexicon.csv",fixtures/"lexical_statistics.csv")
    assert isinstance(pipeline.scorer,MultiCriteriaEvaluator)
    assert pipeline.detector._model is None
    assert pipeline.context_analyzer.backend._model is None
    assert pipeline.scorer.semantic.backend._model is None


def test_explanations_preserve_ranking_and_weighted_contributions(pipeline, path):
    result = pipeline.rank_vocabulary(path, "A1", 10)
    ranked_before = result.ranked_words
    image_calls = pipeline.scorer.semantic.backend.encode_image.call_count
    text_calls = pipeline.scorer.semantic.backend.encode_text.call_count
    explanations = result.explain()
    assert result.ranked_words == ranked_before
    assert [explanation.word for explanation in explanations] == [word.word for word in ranked_before]
    for explanation, ranked in zip(explanations, ranked_before):
        assert sum(explanation.final["weighted_contributions"].values()) == pytest.approx(ranked.final_score, abs=1e-9)
        assert explanation.final["criterion_scores"] == ranked.scores.as_dict()
        assert explanation.final["R"] == ranked.final_score
    cup = next(explanation for explanation in explanations if explanation.word == "cup")
    assert cup.criteria["C_vis"]["confidence"] == 0.9
    assert cup.criteria["C_sem"]["clip_similarity"] == 1
    assert cup.criteria["C_sem"]["transformed_score"] == 1
    assert cup.criteria["C_level"]["detected_cefr"].value == "A1"
    assert cup.criteria["C_level"]["distance"] == 0
    assert cup.criteria["C_level"]["lambda"] == 1
    assert cup.criteria["C_edu"]["frequency"] == 1000
    assert cup.criteria["C_ctx"]["caption_evidence"] == 1
    assert pipeline.scorer.semantic.backend.encode_image.call_count == image_calls
    assert pipeline.scorer.semantic.backend.encode_text.call_count == text_calls
    assert result.explain() == explanations


def test_explain_unknown_values(pipeline, path):
    result = pipeline.rank_vocabulary(path, "A1", 10)
    red = next(explanation for explanation in result.explain() if explanation.word == "red")
    assert red.criteria["C_level"]["detected_cefr"] is None
    assert red.criteria["C_level"]["distance"] is None
    assert red.criteria["C_level"]["unknown"]
    assert red.criteria["C_edu"]["frequency"] is None


def test_explain_after_minmax_uses_normalized_contributions(pipeline, path):
    training = pipeline.rank_vocabulary(path, "A1", 10)
    pipeline.normalizer = ScoreNormalizer("min-max").fit(training.criterion_matrix)
    result = pipeline.rank_vocabulary(path, "A1", 10)
    for explanation, ranked in zip(result.explain(), result.ranked_words):
        assert explanation.final["criterion_scores"] == ranked.scores.as_dict()
        assert sum(explanation.final["weighted_contributions"].values()) == pytest.approx(ranked.final_score)
        assert explanation.criteria["C_sem"]["transformed_score"] == 1


@pytest.mark.parametrize("method", ["visual","semantic","cefr","educational"])
def test_baseline_pipeline_same_candidates_and_explain(pipeline,path,method):
    proposed = pipeline.rank_vocabulary(path,"A1",99)
    baseline = pipeline.rank_vocabulary(path,"A1",99,ranking_method=method)
    assert baseline.candidates == proposed.candidates
    assert baseline.criterion_matrix.as_values(normalized=True) == proposed.criterion_matrix.as_values(normalized=True)
    assert baseline.ranking_method == method
    for ranked,explanation in zip(baseline.ranked_words,baseline.explain()):
        assert ranked.final_score == getattr(ranked.scores,method)
        assert sum(explanation.final["weighted_contributions"].values()) == ranked.final_score
        assert explanation.final["criterion_weights"][method] == 1
