from pathlib import Path

import pytest

from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
from vocabulary_ranking.models import CEFRLevel, CriterionScores, VocabularyCandidate
from vocabulary_ranking.ranking.normalization import NormalizerNotFittedError, ScoreNormalizer


def matrix(*values):
    rows = tuple(CandidateEvaluation(VocabularyCandidate(f"word{i}"),
        CriterionScores(*v) if isinstance(v, tuple) else CriterionScores(v,v,v,v,v),
        {"cefr": True}, None, {"source": "fixture"}) for i,v in enumerate(values))
    return CriterionMatrix(rows, CEFRLevel.A1, Path("image.png"), (), {})


def test_identity_preserves_raw_and_order():
    raw = matrix(0.8, 0.2)
    result = ScoreNormalizer().transform(raw)
    assert result is not raw
    assert result.as_values(normalized=True) == raw.as_values()
    assert result.rows[0].candidate is raw.rows[0].candidate
    assert result.rows[0].raw_scores is raw.rows[0].raw_scores
    assert result.rows[0].missing_data == raw.rows[0].missing_data
    assert result.rows[0].provenance == raw.rows[0].provenance
    assert raw.rows[0].normalized_scores is None


def test_min_max_per_criterion():
    raw = matrix((0.2,0.8,0.4,0.1,0.9), (0.8,0.2,0.6,0.9,0.1), (0.5,0.5,0.5,0.5,0.5))
    result = ScoreNormalizer("min-max").fit_transform(raw)
    assert result.as_values() == raw.as_values()
    assert result.as_values(normalized=True)[0] == (0,1,0,0,1)
    assert result.as_values(normalized=True)[1] == (1,0,1,1,0)
    assert result.as_values(normalized=True)[2] == pytest.approx((0.5,)*5)


@pytest.mark.parametrize("constant", [0,0.5,1])
def test_constant_columns(constant):
    normalizer = ScoreNormalizer("min-max", constant_score=constant).fit(matrix(0.5,0.5))
    assert normalizer.transform(matrix(0.1,0.9)).as_values(normalized=True) == ((constant,)*5,)*2


def test_training_fit_does_not_leak_validation_data():
    normalizer = ScoreNormalizer("min-max").fit([matrix(0.2), matrix(0.8)])
    ranges = normalizer.fitted_ranges
    result = normalizer.transform(matrix(0,0.5,1))
    assert result.as_values(normalized=True)[0] == (0,)*5
    assert result.as_values(normalized=True)[1] == pytest.approx((0.5,)*5)
    assert result.as_values(normalized=True)[2] == (1,)*5
    assert normalizer.fitted_ranges is ranges
    assert ranges["visual"].minimum == 0.2
    assert ranges["visual"].maximum == 0.8


def test_unfitted_and_empty():
    with pytest.raises(NormalizerNotFittedError):
        ScoreNormalizer("min-max").transform(matrix(0.5))
    with pytest.raises(ValueError):
        ScoreNormalizer("min-max").fit(matrix())
    normalizer = ScoreNormalizer("min-max").fit(matrix(0,1))
    assert normalizer.transform(matrix()).rows == ()
    assert ScoreNormalizer().transform(matrix()).rows == ()
    ranges = normalizer.fitted_ranges
    with pytest.raises(ValueError):
        normalizer.fit(matrix())
    assert normalizer.fitted_ranges is ranges


def test_parameters_immutable_and_metadata_snapshot():
    normalizer = ScoreNormalizer("min-max").fit(matrix(0,1))
    result = normalizer.transform(matrix(0.5))
    with pytest.raises(TypeError):
        normalizer.fitted_ranges["visual"] = None
    normalizer.fit(matrix(0.2,0.8))
    assert result.normalization_parameters["ranges"]["visual"] == {"minimum":0, "maximum":1}


@pytest.mark.parametrize("value", [float("nan"),float("inf"),True,"0.5"])
def test_invalid_raw_values(value):
    row = dict.fromkeys(("visual","semantic","cefr","educational","context"),value)
    with pytest.raises(ValueError):
        ScoreNormalizer().normalize([row])


def test_identity_rejects_unbounded_and_incomplete():
    with pytest.raises(ValueError):
        ScoreNormalizer().normalize([dict.fromkeys(("visual","semantic","cefr","educational","context"),2)])
    with pytest.raises(ValueError):
        ScoreNormalizer().normalize([{"visual":0.5}])


def test_normalized_access_requires_transform():
    with pytest.raises(ValueError):
        matrix(0.5).as_values(normalized=True)


def test_invalid_strategy():
    with pytest.raises(ValueError):
        ScoreNormalizer("softmax")
