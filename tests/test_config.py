from pathlib import Path
import pytest
from vocabulary_ranking.config import RankingConfig, RankingWeights
from vocabulary_ranking.models import CEFRLevel


def test_default_weights_and_json():
    weights = RankingWeights()
    assert sum(weights.as_dict().values()) == pytest.approx(1)
    assert RankingWeights.from_json(Path(__file__).parents[1] / "configs/weights.json") == weights


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, 0.5])
def test_invalid_weights(value):
    with pytest.raises(ValueError):
        RankingWeights(visual=value)


def test_sum_tolerance():
    RankingWeights(visual=0.25 + 1e-10)
    with pytest.raises(ValueError):
        RankingWeights(visual=0.25 + 1e-7)


def test_zero_weight_allowed():
    RankingWeights(visual=1, semantic=0, cefr=0, educational=0, context=0)


@pytest.mark.parametrize("level", list(CEFRLevel))
def test_cefr_levels(level):
    assert RankingConfig(level.value, 5).target_level is level


@pytest.mark.parametrize("level", ["A0", "a1", "", None])
def test_invalid_cefr(level):
    with pytest.raises(ValueError):
        RankingConfig(level, 5)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "5"])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        RankingConfig("B1", k)
