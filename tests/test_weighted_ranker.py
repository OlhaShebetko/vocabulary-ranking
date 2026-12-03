from pathlib import Path

import pytest

from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.models import CEFRLevel, CriterionScores, VocabularyCandidate
from vocabulary_ranking.ranking.normalization import ScoreNormalizer
from vocabulary_ranking.ranking.ranker import WeightedSumRanker, top_k


def uniform(value):
    return CriterionScores(value,value,value,value,value)


def test_manual_arithmetic_and_preserved_scores():
    scores = CriterionScores(0.8,0.6,1,0.4,0.2)
    result = WeightedSumRanker().rank(["cup"], [scores])
    assert result[0].final_score == pytest.approx(0.2+0.15+0.2+0.06+0.03)
    assert result[0].scores is scores
    assert result[0].rank == 1


def test_descending_and_top_k():
    ranker = WeightedSumRanker()
    result = ranker.rank(["rare","best","middle"], [uniform(0.1),uniform(0.9),uniform(0.5)])
    assert [r.word for r in result] == ["best","middle","rare"]
    assert [r.rank for r in result] == [1,2,3]
    assert top_k(result, 9) == result
    assert top_k(result, 1) == result[:1]
    assert ranker.rank_top_k(["rare","best"], [uniform(0.1),uniform(0.9)], 1)[0].word == "best"


def test_tie_breaking_semantic_then_alphabetical():
    scores = [CriterionScores(1,0,0,0,0), CriterionScores(0,1,0,0,0), CriterionScores(0,1,0,0,0)]
    result = WeightedSumRanker().rank(["aardvark","zebra","apple"], scores)
    assert [r.word for r in result] == ["apple","zebra","aardvark"]
    assert all(r.final_score == 0.25 for r in result)


def test_empty():
    assert WeightedSumRanker().rank([], []) == []
    assert WeightedSumRanker().rank_top_k([], [], 1) == []


@pytest.mark.parametrize("value", [0,0.1,0.5,1])
def test_bounds(value):
    score = WeightedSumRanker().rank(["cup"], [uniform(value)])[0].final_score
    assert 0 <= score <= 1


@pytest.mark.parametrize("kwargs", [{"visual":-0.1}, {"semantic":float("nan")},
    {"context":float("inf")}, {"visual":0.5}, {"visual":True}])
def test_invalid_weights(kwargs):
    with pytest.raises(ValueError):
        RankingWeights(**kwargs)


def test_valid_zero_weights_and_tolerance():
    weights = RankingWeights(visual=1,semantic=0,cefr=0,educational=0,context=0)
    assert WeightedSumRanker(weights).rank(["cup"], [uniform(1)])[0].final_score == 1
    almost = RankingWeights(visual=0.25+1e-10)
    assert WeightedSumRanker(almost).rank(["cup"], [uniform(1)])[0].final_score == 1


@pytest.mark.parametrize("k", [0,-1,True,1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        top_k([],k)


def test_invalid_alignment_duplicates_and_scores():
    with pytest.raises(ValueError):
        WeightedSumRanker().rank(["cup"], [])
    with pytest.raises(ValueError):
        WeightedSumRanker().rank(["cup","CUP"], [uniform(0),uniform(1)])
    with pytest.raises(ValueError):
        WeightedSumRanker().rank(["cup"], [dict(visual=0)])
    with pytest.raises(ValueError):
        WeightedSumRanker({"visual":1})


def test_normalized_matrix_adapter():
    raw = CriterionMatrix((CandidateEvaluation(VocabularyCandidate("cup"),uniform(0.5),{},None,{}),),
                          CEFRLevel.A1,Path("image.png"),(),{})
    with pytest.raises(ValueError):
        WeightedSumRanker().rank_matrix(raw)
    assert WeightedSumRanker().rank_matrix(ScoreNormalizer().transform(raw))[0].final_score == pytest.approx(0.5)
