import pytest
from vocabulary_ranking.models import CriterionScores, DetectedObject, RankedWord, SceneContext, VocabularyCandidate


def test_valid_entities():
    obj = DetectedObject("cat", 0.9, (0.1, 0.2, 0.5, 0.8), 0.24)
    assert obj.label == "cat"
    assert SceneContext().caption is None
    assert VocabularyCandidate("cat", ("object",)).metadata == {}
    scores = CriterionScores(0, 0.25, 0.5, 0.75, 1)
    assert RankedWord("cat", scores, 0.5, 1).scores == scores


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_scores(value):
    with pytest.raises(ValueError):
        CriterionScores(value, 0, 0, 0, 0)


@pytest.mark.parametrize("bbox", [(0, 0, 0, 1), (0.8, 0, 0.2, 1), (-0.1, 0, 1, 1), (0, 0, 1)])
def test_invalid_bbox(bbox):
    with pytest.raises(ValueError):
        DetectedObject("cat", 0.9, bbox, 0.2)


@pytest.mark.parametrize("field", ["confidence", "area_ratio"])
def test_invalid_object_probability(field):
    values = dict(label="cat", confidence=0.9, bbox=(0, 0, 1, 1), area_ratio=0.5)
    values[field] = 1.1
    with pytest.raises(ValueError):
        DetectedObject(**values)


@pytest.mark.parametrize("word", ["", "   "])
def test_empty_word(word):
    with pytest.raises(ValueError):
        VocabularyCandidate(word)


@pytest.mark.parametrize("rank", [0, -1, 1.5, True])
def test_invalid_rank(rank):
    with pytest.raises(ValueError):
        RankedWord("cat", CriterionScores(0, 0, 0, 0, 0), 0, rank)


def test_metadata_is_not_shared():
    assert VocabularyCandidate("cat").metadata is not VocabularyCandidate("dog").metadata
