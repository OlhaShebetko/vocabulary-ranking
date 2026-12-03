from types import SimpleNamespace

import pytest

from vocabulary_ranking.config import RankingConfig
from vocabulary_ranking.models import DetectedObject, SceneContext
from vocabulary_ranking.pipeline.service import VocabularyRankingPipeline
from vocabulary_ranking.ranking.normalization import UnitIntervalNormalizer
from vocabulary_ranking.vocabulary.generator import VocabularyCandidateGenerator
from vocabulary_ranking.vocabulary.normalization import EnglishLexicalNormalizer


def obj(label):
    return DetectedObject(label, 0.9, (0, 0, 1, 1), 1)


def test_duplicates_and_sources():
    result = VocabularyCandidateGenerator().generate(
        [obj("Cup"), obj("cups"), obj("cup")],
        SceneContext(related_concepts=("CUP",), caption="The cups and a cup."))
    assert len(result) == 1
    assert result[0].word == "cup"
    assert result[0].sources == ("object", "related_concept", "caption")
    assert ("object", "cups") in result[0].metadata["original_units"]


def test_all_sources():
    context = SceneContext(scene_labels=("cafe",), actions=("drinking",), roles=("waiter",),
                           attributes=("red",), related_concepts=("coffee",),
                           caption="A waiter drinks coffee from a red cup in a cafe.")
    result = {c.word: c for c in VocabularyCandidateGenerator().generate([obj("cup")], context)}
    assert result["cup"].sources == ("object", "caption")
    assert result["drink"].sources == ("action", "caption")
    assert result["waiter"].sources == ("role", "caption")
    assert result["cafe"].sources == ("scene", "caption")
    assert result["red"].sources == ("attribute", "caption")
    assert result["coffee"].sources == ("related_concept", "caption")


@pytest.mark.parametrize("text, expected", [
    ("  CUP!!! (Dog), 'cat'.  ", ("cup", "dog", "cat")),
    ("CUP cup Cups", ("cup",)),
    ("cups children mice drinking running ate", ("cup", "child", "mouse", "drink", "run", "eat")),
    ("the a an and is are with in on to this they", ()),
    ("123 3.14 cup2 2dogs qzxfoobar schule кошка catкошка", ()),
    ("<pad> <s> </s> [CLS] [SEP] [UNK] [MASK] cup", ("cup",)),
    ("don't can't person's dog’s", ("person", "dog")),
    ("https://example.com/cup hello@example.com cat", ("cat",)),
    ("", ()),
])
def test_normalization(text, expected):
    assert EnglishLexicalNormalizer().normalize(text) == expected


def test_empty_context():
    assert VocabularyCandidateGenerator().generate([], SceneContext()) == []


def test_object_only():
    result = VocabularyCandidateGenerator().generate([obj("dog"), obj("cats")], SceneContext())
    assert [c.word for c in result] == ["dog", "cat"]
    assert all(c.sources == ("object",) for c in result)


def test_context_only():
    result = VocabularyCandidateGenerator().generate([], SceneContext(actions=("reading",), caption="A child reads a book."))
    assert [c.word for c in result] == ["read", "child", "book"]
    assert result[0].sources == ("action", "caption")


def test_multiword_expression_preserved():
    result = VocabularyCandidateGenerator().generate([obj("traffic light")], SceneContext())
    assert [c.word for c in result] == ["traffic", "light"]
    assert all(c.metadata["multiword_expressions"] == ("traffic light",) for c in result)
    assert all(c.metadata["original_units"] == (("object", "traffic light"),) for c in result)


def test_caption_sentence_preserved_without_asserting_expression():
    result = VocabularyCandidateGenerator().generate([], SceneContext(caption="A dog is running."))
    assert result[0].metadata["original_units"] == (("caption", "A dog is running."),)
    assert result[0].metadata["multiword_expressions"] == ()


def test_repeat_calls_are_independent_and_deterministic():
    generator = VocabularyCandidateGenerator()
    first = generator.generate([obj("cup")], SceneContext())
    assert generator.generate([obj("dog")], SceneContext())[0].word == "dog"
    assert generator.generate([obj("cup")], SceneContext()) == first


def test_invalid_input():
    with pytest.raises(ValueError):
        VocabularyCandidateGenerator().generate(["cup"], SceneContext())
    with pytest.raises(ValueError):
        VocabularyCandidateGenerator().generate([], None)
    with pytest.raises(ValueError):
        EnglishLexicalNormalizer().normalize(None)


def test_injected_normalizer():
    normalizer = SimpleNamespace(normalize=lambda text: ("custom",))
    result = VocabularyCandidateGenerator(normalizer).generate([obj("unusual")], SceneContext())
    assert result[0].word == "custom"


def test_existing_pipeline_uses_generator():
    pipeline = VocabularyRankingPipeline(
        SimpleNamespace(preprocess=lambda image: image),
        SimpleNamespace(detect=lambda image: [obj("cups")]),
        SimpleNamespace(analyze=lambda image, objects: SceneContext(caption="a cup")),
        VocabularyCandidateGenerator(),
        SimpleNamespace(score=lambda *args: dict.fromkeys(
            ("visual", "semantic", "cefr", "educational", "context"), 0.5)),
        UnitIntervalNormalizer(),
    )
    assert pipeline.run(object(), RankingConfig("A1", 5))[0].word == "cup"
