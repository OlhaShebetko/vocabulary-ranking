from math import log1p
from pathlib import Path
from types import SimpleNamespace

import pytest

from vocabulary_ranking.config import EducationalValueConfig
from vocabulary_ranking.criteria.educational import EducationalValueScorer, UnknownLexicalFrequencyError
from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider, InvalidLexicalStatisticsError
from vocabulary_ranking.models import CEFRLevel, SceneContext, VocabularyCandidate

FIXTURE = Path(__file__).parent / "fixtures/lexical_statistics.csv"


@pytest.fixture
def scorer():
    return EducationalValueScorer(LocalLexicalStatisticsProvider(FIXTURE))


def test_frequency_monotonicity_and_normalization(scorer):
    values = [scorer.evaluate(VocabularyCandidate(w)).final_score for w in ("absent", "nuance", "waiter", "cup")]
    assert values == sorted(values)
    assert all(a < b for a, b in zip(values, values[1:]))
    assert values[0] == 0 and values[-1] == 1
    assert values[2] == pytest.approx(log1p(10)/log1p(1000))
    assert values[2] > 10/1000  # log compression relative to linear scaling


def test_subfeatures_and_additional_fields(scorer):
    result = scorer.evaluate(VocabularyCandidate("waiter"))
    assert result.available_subfeatures["frequency"] == 10
    assert result.available_subfeatures["log_frequency"] == pytest.approx(log1p(10))
    assert result.available_subfeatures["normalized_frequency"] == result.final_score
    assert result.additional_fields == {"pos": "noun"}
    assert result.missing_data == {"word": False, "frequency": False}
    assert "communicative_usefulness" not in result.available_subfeatures


@pytest.mark.parametrize("word, missing_word", [("unknownword", True), ("unmeasured", False)])
def test_unknown_and_missing_frequency(scorer, word, missing_word):
    result = scorer.evaluate(VocabularyCandidate(word))
    assert result.final_score == 0.5
    assert result.missing_data == {"word": missing_word, "frequency": True}
    assert "frequency" not in result.available_subfeatures


def test_unknown_policies():
    provider = LocalLexicalStatisticsProvider(FIXTURE)
    word = VocabularyCandidate("unknownword")
    assert EducationalValueScorer(provider, EducationalValueConfig(unknown_score=0.3)).evaluate(word).final_score == 0.3
    assert EducationalValueScorer(provider, EducationalValueConfig(unknown_frequency="zero")).evaluate(word).final_score == 0
    with pytest.raises(UnknownLexicalFrequencyError):
        EducationalValueScorer(provider, EducationalValueConfig(unknown_frequency="error")).evaluate(word)


@pytest.mark.parametrize("frequency", [0, 0.01, 1, 10, 1000, 1e200])
def test_bounds_with_replaceable_provider(frequency):
    provider = SimpleNamespace(max_frequency=1e200, get_statistics=lambda word: SimpleNamespace(frequency=frequency, additional_fields={}))
    assert 0 <= EducationalValueScorer(provider).evaluate(VocabularyCandidate("cup")).final_score <= 1


def test_zero_dataset_and_empty_dataset(tmp_path):
    path = tmp_path / "stats.csv"
    path.write_text("word,frequency\ncup,0\n")
    result = EducationalValueScorer(LocalLexicalStatisticsProvider(path)).evaluate(VocabularyCandidate("cup"))
    assert result.final_score == 0 and not result.missing_data["frequency"]
    path.write_text("word,frequency\n")
    assert LocalLexicalStatisticsProvider(path).max_frequency == 0


@pytest.mark.parametrize("raw", ["-1", "NaN", "inf", "-inf", "abc"])
def test_invalid_frequency(tmp_path, raw):
    path = tmp_path / "stats.csv"
    path.write_text(f"word,frequency\ncup,{raw}\n")
    with pytest.raises(InvalidLexicalStatisticsError):
        LocalLexicalStatisticsProvider(path)


@pytest.mark.parametrize("content", ["word,count\ncup,1\n", "word,frequency\n,1\n", "word,frequency\ncup\n", "word,frequency\ncup,1,extra\n", "word,frequency\ncup,1\nCUP,2\n", "word,frequency,frequency\ncup,1,1\n"])
def test_invalid_csv(tmp_path, content):
    path = tmp_path / "stats.csv"
    path.write_text(content)
    with pytest.raises(InvalidLexicalStatisticsError):
        LocalLexicalStatisticsProvider(path)


def test_lookup_duplicates_and_bom(tmp_path):
    path = tmp_path / "stats.csv"
    path.write_text("word,frequency\ncup,1\n CUP ,1\n", encoding="utf-8-sig")
    provider = LocalLexicalStatisticsProvider(path)
    assert provider.get_statistics(" CUP ").frequency == 1
    assert provider.get_statistics("cups") is None


def test_criterion_interface(scorer):
    assert scorer.score(VocabularyCandidate("cup"), object(), [], SceneContext(), CEFRLevel.A1) == 1


@pytest.mark.parametrize("kwargs", [{"unknown_frequency": "guess"}, {"unknown_score": -1}, {"unknown_score": 2}, {"unknown_score": float("nan")}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EducationalValueConfig(**kwargs)


def test_config_json():
    assert EducationalValueConfig.from_json(Path(__file__).parents[1]/"configs/educational_value.json") == EducationalValueConfig()
