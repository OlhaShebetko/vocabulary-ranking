from pathlib import Path
import pytest

from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.models import CEFRLevel, CriterionScores, VocabularyCandidate
from vocabulary_ranking.ranking.strategies import METHODS, create_ranker, compare_rankings
from vocabulary_ranking.ranking.ranker import WeightedSumRanker


@pytest.mark.parametrize("method", METHODS[1:])
def test_only_selected_score_and_alphabetical_ties(method):
    names = ("visual","semantic","cefr","educational","context")
    high = dict.fromkeys(names,0)
    high[method] = 0.8
    low = dict.fromkeys(names,1)
    low[method] = 0.2
    result = create_ranker(method).rank(["zebra","apple","middle"],
        [CriterionScores(**high),CriterionScores(**high),CriterionScores(**low)])
    assert [row.word for row in result] == ["apple","zebra","middle"]
    assert [row.final_score for row in result] == [0.8,0.8,0.2]
    assert [row.rank for row in result] == [1,2,3]
    assert result[2].scores.context == 1


def test_visual_tie_does_not_use_semantic():
    result = create_ranker("visual").rank(["zebra","apple"],
        [CriterionScores(0.5,1,0,0,0),CriterionScores(0.5,0,0,0,0)])
    assert [r.word for r in result] == ["apple","zebra"]


def test_proposed_unchanged():
    scores = [CriterionScores(1,0,0,0,0),CriterionScores(0,1,0,0,0)]
    assert create_ranker().rank(["apple","zebra"],scores) == WeightedSumRanker().rank(["apple","zebra"],scores)


def test_fair_comparison_uses_identical_matrix():
    scores = [CriterionScores(0.8,0.2,0.9,0.1,0.5),CriterionScores(0.2,0.8,0.1,0.9,0.5)]
    matrix = CriterionMatrix(tuple(CandidateEvaluation(VocabularyCandidate(word),score,{},None,{},score)
        for word,score in zip(("cup","dog"),scores)),CEFRLevel.A1,Path("image.png"),(),{})
    result = compare_rankings(matrix)
    assert set(result) == set(METHODS)
    for method, ranked in result.items():
        assert {r.word for r in ranked} == {"cup","dog"}
        assert {r.word:r.scores for r in ranked} == {"cup":scores[0],"dog":scores[1]}
    assert result["visual"][0].word == result["cefr"][0].word == "cup"
    assert result["semantic"][0].word == result["educational"][0].word == "dog"


@pytest.mark.parametrize("method",METHODS)
def test_empty(method):
    assert create_ranker(method).rank([],[]) == []


def test_invalid_method():
    with pytest.raises(ValueError):
        create_ranker("context")
