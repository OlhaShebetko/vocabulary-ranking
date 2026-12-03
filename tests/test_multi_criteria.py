from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest

from vocabulary_ranking.criteria.evaluator import InvalidCriterionScoreError, MultiCriteriaEvaluator
from vocabulary_ranking.criteria.visual import VisualRelevanceResult, VisualSubScores
from vocabulary_ranking.criteria.cefr import CEFRRelevanceResult
from vocabulary_ranking.criteria.educational import EducationalValueResult
from vocabulary_ranking.criteria.contextual import ContextualSuitabilityResult, ContextualSubScores
from vocabulary_ranking.models import CEFRLevel, ContextEvidence, SceneContext, VocabularyCandidate
from vocabulary_ranking.vision.image import ImageData


@pytest.fixture
def image():
    return ImageData(Image.new("RGB", (4, 3)), Path("input.png"), "PNG")


@pytest.fixture
def evaluator():
    visual = Mock()
    visual.evaluate.return_value = VisualRelevanceResult(VisualSubScores(confidence=0.8), 0.7, 1, ("cup",))
    semantic = Mock()
    semantic.score_batch.return_value = [0.8, 0.2]
    cefr = Mock()
    cefr.evaluate.return_value = CEFRRelevanceResult("cup", None, CEFRLevel.A1, True, "default", 0.5)
    educational = Mock()
    educational.evaluate.return_value = EducationalValueResult("cup", 0.3, {}, {"word": False, "frequency": True}, {}, "default")
    contextual = Mock()
    contextual.evaluate.return_value = ContextualSuitabilityResult("cup", 0.6, ContextualSubScores(), ("caption", "detector"), (), ("a cup",))
    return MultiCriteriaEvaluator(visual, semantic, cefr, educational, contextual)


def test_matrix_order_scores_and_provenance(evaluator, image):
    candidates = [VocabularyCandidate("cup", ("object", "caption")), VocabularyCandidate("dog")]
    evidence = ContextEvidence("caption", "a cup", "caption")
    context = SceneContext(caption="a cup", provenance=(evidence,))
    result = evaluator.evaluate(image, [], context, candidates, "A1")
    assert result.columns == ("visual", "semantic", "cefr", "educational", "context")
    assert [row.candidate for row in result.rows] == candidates
    assert result.as_values() == ((0.7, 0.8, 0.5, 0.3, 0.6), (0.7, 0.2, 0.5, 0.3, 0.6))
    assert result.context_provenance == (evidence,)
    assert result.image_source == image.source_path
    assert result.rows[0].provenance["candidate_sources"] == ("object", "caption")
    assert result.rows[0].missing_data == {"cefr": True, "lexical_word": False, "frequency": True, "caption": False}
    assert result.rows[0].breakdown["visual"].sub_scores.confidence == 0.8
    evaluator.semantic.score_batch.assert_called_once_with(candidates, image)
    assert evaluator.visual.evaluate.call_count == evaluator.cefr.evaluate.call_count == 2
    evaluator.semantic.score.assert_not_called()


def test_empty_candidates(evaluator, image):
    result = evaluator.evaluate(image, [], SceneContext(), [], CEFRLevel.B1)
    assert result.rows == result.as_values() == ()
    for scorer in (evaluator.visual, evaluator.semantic, evaluator.cefr, evaluator.educational, evaluator.contextual):
        scorer.evaluate.assert_not_called()
        scorer.score_batch.assert_not_called()


def test_optional_breakdown_and_missing_caption(evaluator, image):
    evaluator.semantic.score_batch.return_value = [0.5]
    result = evaluator.evaluate(image, [], SceneContext(), [VocabularyCandidate("cup")], "B1", include_breakdown=False)
    assert result.rows[0].breakdown is None
    assert result.rows[0].missing_data["caption"]
    assert result.rows[0].provenance["word_cefr"] is None


@pytest.mark.parametrize("criterion", ["visual", "semantic", "cefr", "educational", "contextual"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5"])
def test_invalid_main_scores(evaluator, image, criterion, invalid):
    if criterion == "semantic":
        evaluator.semantic.score_batch.return_value = [invalid]
    else:
        evaluator.semantic.score_batch.return_value = [0.5]
        scorer = getattr(evaluator, criterion)
        scorer.evaluate.return_value = replace(scorer.evaluate.return_value, final_score=invalid)
    with pytest.raises(InvalidCriterionScoreError):
        evaluator.evaluate(image, [], SceneContext(), [VocabularyCandidate("cup")], "A1")


@pytest.mark.parametrize("output", [[], [0.1, 0.2], None])
def test_semantic_batch_alignment(evaluator, image, output):
    evaluator.semantic.score_batch.return_value = output
    with pytest.raises(InvalidCriterionScoreError):
        evaluator.evaluate(image, [], SceneContext(), [VocabularyCandidate("cup")], "A1")


def test_same_instances_reused_and_duplicates_preserved(evaluator, image):
    candidates = [VocabularyCandidate("cup"), VocabularyCandidate("cup")]
    for _ in range(2):
        matrix = evaluator.evaluate(image, [], SceneContext(), candidates, "A1")
        assert len(matrix.rows) == 2
    assert evaluator.semantic.score_batch.call_count == 2
    assert evaluator.visual.evaluate.call_count == 4


def test_invalid_target_before_inference(evaluator, image):
    with pytest.raises(ValueError):
        evaluator.evaluate(image, [], SceneContext(), [VocabularyCandidate("cup")], "A0")
    evaluator.semantic.score_batch.assert_not_called()


def test_real_light_scorers_with_mock_semantic(image):
    from vocabulary_ranking.cefr.provider import LocalCEFRProvider
    from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider
    from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
    from vocabulary_ranking.criteria.cefr import CEFRSuitabilityScorer
    from vocabulary_ranking.criteria.educational import EducationalValueScorer
    from vocabulary_ranking.criteria.contextual import ContextualSuitabilityScorer
    from vocabulary_ranking.criteria.semantic import SemanticRelevanceScorer
    fixture = Path(__file__).parent / "fixtures"
    backend = Mock()
    backend.encode_image.return_value = [1, 0]
    backend.encode_text.return_value = [[1, 0], [0, 1]]
    evaluator = MultiCriteriaEvaluator(
        VisualRelevanceScorer(), SemanticRelevanceScorer(backend=backend),
        CEFRSuitabilityScorer(LocalCEFRProvider(fixture/"cefr_lexicon.csv")),
        EducationalValueScorer(LocalLexicalStatisticsProvider(fixture/"lexical_statistics.csv")),
        ContextualSuitabilityScorer())
    result = evaluator.evaluate(image, [], SceneContext(caption="a cup"),
                                [VocabularyCandidate("cup"), VocabularyCandidate("unknownword")], "A1")
    assert result.rows[0].raw_scores.cefr == result.rows[0].raw_scores.educational == 1
    assert result.rows[1].missing_data["cefr"] and result.rows[1].missing_data["frequency"]
    assert result.scorer_provenance["cefr"]["dataset_path"].endswith("cefr_lexicon.csv")
    assert result.scorer_provenance["semantic"]["config"]["prompt_template"] == "a photo of {word}"
    backend.encode_image.assert_called_once()
    backend.encode_text.assert_called_once()
