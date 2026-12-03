"""Small manual checks of the independent replay, without model inference."""
import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("table49_audit", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def row(word, **scores):
    return {"candidate": {"word": word}, "normalized_scores": {c: scores.get(c, 0.0) for c in audit.CRITERIA}}


def test_manual_graded_ndcg():
    expected = (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3))
    assert audit.independent_ndcg(["b", "a"], {"a": 3, "b": 1}) == pytest.approx(expected)


def test_ideal_short_empty_and_missing():
    assert audit.independent_ndcg(["a"], {"a": 1}) == 1
    assert audit.independent_ndcg([], {"a": 1}) == 0
    assert audit.independent_ndcg(["a"], {}) == 0
    assert audit.independent_ndcg(["unjudged"], {"a": 1}) == 0


def test_duplicates_consume_positions_without_double_gain():
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert audit.independent_ndcg(["a", "a", "b"], {"a": 1, "b": 1}) == pytest.approx(expected)


@pytest.mark.parametrize("criterion", audit.METHODS[:-1])
def test_baseline_only_selected_criterion_and_alphabetical_ties(criterion):
    rows = [row("b", **{criterion: .4, "context": 1}), row("a", **{criterion: .4}), row("c", **{criterion: .8})]
    assert audit.independent_order(rows, criterion, {}) == ["c", "a", "b"]


def test_proposed_semantic_tie_breaking():
    weights = {c: float(c == "visual") for c in audit.CRITERIA}
    rows = [row("a", visual=.5, semantic=.1), row("b", visual=.5, semantic=.8)]
    assert audit.independent_order(rows, "proposed", weights) == ["b", "a"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.1, 1.1])
def test_invalid_scores_rejected(value):
    with pytest.raises(ValueError):
        audit.independent_order([row("a", visual=value)], "visual", {})


def test_duplicate_candidate_rejected():
    with pytest.raises(ValueError):
        audit.independent_order([row("a"), row("a")], "visual", {})


def test_paired_bootstrap_deterministic_and_constant():
    assert audit.paired_interval([.1, .2, .3], resamples=30) == audit.paired_interval([.1, .2, .3], resamples=30)
    assert audit.paired_interval([.25] * 4, resamples=30) == (.25, .25)
