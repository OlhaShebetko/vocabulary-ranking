from dataclasses import asdict
from pathlib import Path

import pytest

from vocabulary_ranking.config import VisualRelevanceConfig, VisualRelevanceWeights
from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
from vocabulary_ranking.models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate


def obj(confidence=0.8, bbox=(0.25, 0.25, 0.75, 0.75), label="cup"):
    x1, y1, x2, y2 = bbox
    return DetectedObject(label, confidence, bbox, (x2-x1)*(y2-y1))


def value(objects, word="cup"):
    return VisualRelevanceScorer().evaluate(VocabularyCandidate(word), objects)


def test_exact_object_and_formula():
    result = value([obj()])
    assert result.instance_count == 1
    assert result.matched_labels == ("cup",)
    assert result.sub_scores.confidence == 0.8
    assert result.sub_scores.area == 0.5
    assert result.sub_scores.count == pytest.approx(1/3)
    assert result.sub_scores.position == 1
    assert result.final_score == pytest.approx(0.5*0.8 + 0.25*0.5 + 0.15/3 + 0.1)


def test_high_vs_low_confidence():
    assert value([obj(0.9)]).final_score > value([obj(0.1)]).final_score


def test_large_vs_small_bbox():
    assert value([obj(bbox=(0, 0, 1, 1))]).final_score > value([obj(bbox=(0.45, 0.45, 0.55, 0.55))]).final_score


def test_repeated_object_and_diminishing_returns():
    scores = [value([obj()]*n) for n in (1, 2, 3)]
    assert scores[0].final_score < scores[1].final_score < scores[2].final_score
    assert scores[1].final_score-scores[0].final_score > scores[2].final_score-scores[1].final_score
    assert scores[0].sub_scores.area == scores[2].sub_scores.area


def test_center_vs_edge():
    center = value([obj(bbox=(0.4, 0.4, 0.6, 0.6))])
    edge = value([obj(bbox=(0, 0, 0.2, 0.2))])
    assert center.sub_scores.position == 1
    assert center.final_score > edge.final_score


def test_context_only_has_no_borrowed_confidence():
    scorer = VisualRelevanceScorer()
    result = scorer.score(VocabularyCandidate("kitchen", ("scene", "caption")), object(),
                          [obj(1)], SceneContext(scene_labels=("kitchen",)), CEFRLevel.A1)
    assert result == 0
    assert all(v == 0 for v in asdict(value([obj()], "kitchen").sub_scores).values())


def test_candidate_sources_do_not_replace_visual_grounding():
    assert value([obj()], "cup").final_score > 0
    assert value([], "cup").final_score == 0


def test_plural_and_case_label_match():
    assert value([obj(label=" CUPS! ")]).instance_count == 1
    assert value([obj()], "Cups").instance_count == 1


@pytest.mark.parametrize("label, word", [("hot dog", "dog"), ("traffic light", "light"), ("cup", "mug")])
def test_no_partial_or_synonym_match(label, word):
    assert value([obj(label=label)], word).final_score == 0


def test_other_classes_do_not_change_score():
    assert value([obj()]) == value([obj(), obj(1, label="dog")])


@pytest.mark.parametrize("confidence", [0, 0.5, 1])
@pytest.mark.parametrize("bbox", [(0, 0, 1, 1), (0, 0, 0.001, 0.001), (0.4, 0.4, 0.6, 0.6)])
@pytest.mark.parametrize("n", [1, 2, 100])
def test_bounds(confidence, bbox, n):
    result = value([obj(confidence, bbox)]*n)
    assert 0 <= result.final_score <= 1
    assert all(0 <= v <= 1 for v in asdict(result.sub_scores).values())


def test_disable_position():
    config = VisualRelevanceConfig(weights=VisualRelevanceWeights(0.5, 0.3, 0.2, 0))
    scorer = VisualRelevanceScorer(config)
    center = scorer.evaluate(VocabularyCandidate("cup"), [obj(bbox=(0.25, 0.25, 0.75, 0.75))])
    edge = scorer.evaluate(VocabularyCandidate("cup"), [obj(bbox=(0, 0, 0.5, 0.5))])
    assert center.final_score == edge.final_score


def test_config_file():
    assert VisualRelevanceConfig.from_json(Path(__file__).parents[1]/"configs/visual_relevance.json") == VisualRelevanceConfig()


@pytest.mark.parametrize("kwargs", [{"confidence": -0.1}, {"confidence": float("nan")},
    {"area": float("inf")}, {"count": True}, {"position": 0.5}])
def test_invalid_weights(kwargs):
    with pytest.raises(ValueError):
        VisualRelevanceWeights(**kwargs)


@pytest.mark.parametrize("name", ["area_exponent", "count_scale"])
@pytest.mark.parametrize("v", [0, -1, float("inf"), float("nan"), True])
def test_invalid_parameters(name, v):
    with pytest.raises(ValueError):
        VisualRelevanceConfig(**{name: v})
