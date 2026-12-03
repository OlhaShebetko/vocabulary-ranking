import json
from math import exp
from pathlib import Path

import pytest

from vocabulary_ranking.cefr.provider import InvalidCEFRLexiconError, LocalCEFRProvider
from vocabulary_ranking.config import CEFRScoringConfig
from vocabulary_ranking.criteria.cefr import CEFRSuitabilityScorer, UnknownCEFRLevelError
from vocabulary_ranking.models import CEFRLevel, SceneContext, VocabularyCandidate

FIXTURES = Path(__file__).parent / "fixtures"
WORDS = ("cup", "coffee", "waiter", "concept", "nuance", "abstraction")


@pytest.fixture
def scorer():
    return CEFRSuitabilityScorer(LocalCEFRProvider(FIXTURES / "cefr_lexicon.csv"))


@pytest.mark.parametrize("extension", ["csv", "json"])
def test_local_provider(extension):
    provider = LocalCEFRProvider(FIXTURES / f"cefr_lexicon.{extension}")
    assert [provider.get_level(w) for w in WORDS] == list(CEFRLevel)
    assert provider.get_level(" CUP ") is CEFRLevel.A1
    assert provider.get_level("cups") is None  # No inferred morphological annotation.
    assert provider.get_level("unknownword") is None


def test_ordinal_scale():
    assert [level.ordinal for level in CEFRLevel] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("word, level", list(zip(WORDS, CEFRLevel)))
def test_same_level(scorer, word, level):
    result = scorer.evaluate(VocabularyCandidate(word), level)
    assert result.final_score == 1
    assert result.word_level is level
    assert result.unknown_cefr is False


def test_adjacent_far_and_symmetry(scorer):
    target = CEFRLevel.B1
    score = lambda word: scorer.evaluate(VocabularyCandidate(word), target).final_score
    assert 0 < score("coffee") < 1
    assert score("cup") < score("coffee")
    assert score("coffee") == score("concept") == pytest.approx(exp(-1))
    assert score("cup") == score("nuance")


@pytest.mark.parametrize("level", list(CEFRLevel))
def test_bounds(scorer, level):
    for word in WORDS:
        assert 0 <= scorer.evaluate(VocabularyCandidate(word), level).final_score <= 1


def test_unknown_default(scorer):
    result = scorer.evaluate(VocabularyCandidate("unannotated"), CEFRLevel.C2)
    assert result.final_score == 0.5
    assert result.word_level is None
    assert result.unknown_cefr is True
    assert result.policy == "default"


def test_unknown_configurable_score():
    scorer = CEFRSuitabilityScorer(LocalCEFRProvider(FIXTURES / "cefr_lexicon.csv"),
                                  CEFRScoringConfig(unknown_score=0.3))
    assert scorer.evaluate(VocabularyCandidate("unannotated"), "A1").final_score == 0.3


def test_zero_and_error_unknown_policies():
    provider = LocalCEFRProvider(FIXTURES / "cefr_lexicon.csv")
    result = CEFRSuitabilityScorer(provider, CEFRScoringConfig(unknown_cefr="zero")).evaluate(VocabularyCandidate("unannotated"), "B1")
    assert result.final_score == 0 and result.word_level is None and result.unknown_cefr
    with pytest.raises(UnknownCEFRLevelError):
        CEFRSuitabilityScorer(provider, CEFRScoringConfig(unknown_cefr="error")).evaluate(VocabularyCandidate("unannotated"), "B1")


def test_lambda_control_and_zero():
    provider = LocalCEFRProvider(FIXTURES / "cefr_lexicon.csv")
    candidate = VocabularyCandidate("cup")
    slow = CEFRSuitabilityScorer(provider, CEFRScoringConfig(decay_lambda=0.5))
    fast = CEFRSuitabilityScorer(provider, CEFRScoringConfig(decay_lambda=2))
    assert slow.evaluate(candidate, "B1").final_score > fast.evaluate(candidate, "B1").final_score
    assert CEFRSuitabilityScorer(provider, CEFRScoringConfig(decay_lambda=0)).evaluate(candidate, "C2").final_score == 1


def test_criterion_interface(scorer):
    assert scorer.score(VocabularyCandidate("cup"), object(), [], SceneContext(), CEFRLevel.A1) == 1


@pytest.mark.parametrize("level", ["A0", "B3", "a1", 1, None])
def test_invalid_cefr_in_lexicon(tmp_path, level):
    path = tmp_path / "lexicon.json"
    path.write_text(json.dumps([dict(word="cup", cefr=level)]))
    with pytest.raises(InvalidCEFRLexiconError):
        LocalCEFRProvider(path)


def test_invalid_target(scorer):
    with pytest.raises(ValueError):
        scorer.evaluate(VocabularyCandidate("cup"), "A0")


@pytest.mark.parametrize("extension, content", [
    ("json", "not json"), ("json", '{}'), ("json", '[{"word":"cup"}]'),
    ("json", '[{"word":"", "cefr":"A1"}]'),
    ("csv", "word,level\ncup,A1\n"), ("csv", "word,cefr\ncup\n"),
    ("csv", "word,cefr\ncup,A1,extra\n"),
    ("csv", "word,cefr\ncup,A1\nCUP,B1\n"),
    ("txt", "word,cefr\ncup,A1\n"),
])
def test_invalid_lexicon(tmp_path, extension, content):
    path = tmp_path / f"lexicon.{extension}"
    path.write_text(content)
    with pytest.raises(InvalidCEFRLexiconError):
        LocalCEFRProvider(path)


def test_identical_duplicates_and_bom(tmp_path):
    path = tmp_path / "lexicon.csv"
    path.write_text("word,cefr\ncup,A1\n CUP ,A1\n", encoding="utf-8-sig")
    assert LocalCEFRProvider(path).get_level("cup") is CEFRLevel.A1


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalCEFRProvider(tmp_path / "missing.csv")


@pytest.mark.parametrize("kwargs", [dict(decay_lambda=-1), dict(decay_lambda=float("nan")),
    dict(decay_lambda=float("inf")), dict(decay_lambda=True), dict(unknown_cefr="guess"),
    dict(unknown_score=-0.1), dict(unknown_score=1.1), dict(unknown_score=float("nan"))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CEFRScoringConfig(**kwargs)


def test_config_file():
    assert CEFRScoringConfig.from_json(Path(__file__).parents[1]/"configs/cefr_scoring.json") == CEFRScoringConfig()
