from itertools import permutations
from math import log2

import pytest

from vocabulary_ranking.evaluation.metrics import average_precision, f1_at_k, mean_average_precision, ndcg_at_k, precision_at_k, recall_at_k
from vocabulary_ranking.evaluation.ranking import RankingMetricsEvaluator


def test_manual_binary_example():
    ranking = ["a","x","b","c"]
    reference = {"a","b","z"}
    assert precision_at_k(ranking,reference,3) == pytest.approx(2/3)
    assert recall_at_k(ranking,reference,3) == pytest.approx(2/3)
    assert average_precision(ranking,reference) == pytest.approx((1+2/3)/3)
    assert f1_at_k(ranking,reference,3) == pytest.approx(2/3)
    assert ndcg_at_k(ranking,reference,3) == pytest.approx((1+1/log2(4))/(1+1/log2(3)+1/log2(4)))


def test_manual_graded_ndcg():
    grades = {"a":3,"b":2,"c":1}
    dcg = 3+7/log2(3)+1/log2(4)
    idcg = 7+3/log2(3)+1/log2(4)
    assert ndcg_at_k(["b","a","c"],grades,3) == pytest.approx(dcg/idcg)
    assert ndcg_at_k(["a","b","c"],grades,3) == 1


def test_map_and_cutoff():
    assert mean_average_precision([["a","x","b"],["x","a"]],[{"a","b"},{"a"}]) == pytest.approx(((1+2/3)/2+0.5)/2)
    assert average_precision(["a","b"],{"a","b"},1) == 0.5
    assert mean_average_precision([["a"],[]],[{"a"},set()]) == 0.5
    assert mean_average_precision([],[]) == 0


def test_duplicates_consume_positions_not_credit():
    ranking = ["a","a","b"]
    reference = ["a","a","b"]
    assert precision_at_k(ranking,reference,3) == pytest.approx(2/3)
    assert recall_at_k(ranking,reference,3) == 1
    assert average_precision(ranking,reference) == pytest.approx((1+2/3)/2)
    assert ndcg_at_k(ranking,reference,3) == pytest.approx((1+1/log2(4))/(1+1/log2(3)))


def test_large_k():
    assert precision_at_k(["a"],{"a"},10) == 0.1
    assert recall_at_k(["a"],{"a"},10) == 1
    assert ndcg_at_k(["a"],{"a"},10) == 1


@pytest.mark.parametrize("ranking,reference", [([],set()),([],{"a"}),(["a"],set()),(["a"],{"a":0})])
def test_empty_and_no_relevant(ranking,reference):
    assert precision_at_k(ranking,reference,3) == recall_at_k(ranking,reference,3) == ndcg_at_k(ranking,reference,3) == average_precision(ranking,reference) == f1_at_k(ranking,reference,3) == 0


@pytest.mark.parametrize("k", [0,-1,True,1.5])
def test_invalid_k(k):
    for fn in (precision_at_k,recall_at_k,ndcg_at_k,f1_at_k):
        with pytest.raises(ValueError): fn([],[],k)


@pytest.mark.parametrize("grade", [-1,float("nan"),float("inf"),True,"3"])
def test_invalid_grade(grade):
    with pytest.raises(ValueError): ndcg_at_k(["a"],{"a":grade},1)


def test_mismatched_map_queries():
    with pytest.raises(ValueError): mean_average_precision([[]],[])


def test_numeric_stability_extreme_grades():
    assert ndcg_at_k(["a","b"],{"a":10000,"b":1},2) == 1


def test_independent_direct_gain_reference():
    # Separate direct textbook DCG calculation (no production helpers), testing
    # every ordering, multiple cutoffs, and graded input including relevance 0.
    grades = {"a":3,"b":1,"c":0}
    for ranking in permutations(grades):
        for k in (1,2,3,5):
            gains = [2**grades[word]-1 for word in ranking[:k]]
            dcg = sum(gain/log2(i+2) for i,gain in enumerate(gains))
            ideal = sorted([2**grade-1 for grade in grades.values()],reverse=True)[:k]
            idcg = sum(gain/log2(i+2) for i,gain in enumerate(ideal))
            assert ndcg_at_k(ranking,grades,k) == pytest.approx(dcg/idcg)


def test_adapter_materializes_generator_reference():
    result = RankingMetricsEvaluator(2).evaluate(["a","x"],iter(["a"]))
    assert result["precision@2"] == 0.5
    assert result["recall@2"] == 1
    assert result["average_precision"] == 1
