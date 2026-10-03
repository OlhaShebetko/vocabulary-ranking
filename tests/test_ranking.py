import pytest
from vocabulary_ranking.config import RankingConfig, RankingWeights
from vocabulary_ranking.models import CriterionScores, SceneContext, VocabularyCandidate
from vocabulary_ranking.pipeline.service import VocabularyRankingPipeline
from vocabulary_ranking.ranking.aggregation import weighted_sum
from vocabulary_ranking.ranking.normalization import UnitIntervalNormalizer


def test_weighted_sum():
    assert weighted_sum(CriterionScores(1, 0, 0.5, 0, 1), RankingWeights()) == pytest.approx(0.5)


def test_normalizer_rejects_uncalibrated_scores():
    with pytest.raises(ValueError):
        UnitIntervalNormalizer().normalize([dict(visual=2, semantic=0, cefr=0, educational=0, context=0)])


class FakeComponents:
    def preprocess(self, image):
        return image

    def detect(self, image):
        return []

    def analyze(self, image, objects):
        return SceneContext()

    def generate(self, objects, context):
        return [VocabularyCandidate(w) for w in ("dog", "cat", "apple")]

    def score(self, candidate, image, objects, context, target_level):
        value = 0.2 if candidate.word == "apple" else 0.8
        return dict.fromkeys(("visual", "semantic", "cefr", "educational", "context"), value)


@pytest.mark.parametrize("k, expected", [(1, ["cat"]), (2, ["cat", "dog"]), (9, ["cat", "dog", "apple"])])
def test_pipeline_top_k_and_ties(k, expected):
    fake = FakeComponents()
    pipeline = VocabularyRankingPipeline(fake, fake, fake, fake, fake, UnitIntervalNormalizer())
    result = pipeline.run(object(), RankingConfig("A1", k))
    assert [item.word for item in result] == expected
    assert [item.rank for item in result] == list(range(1, len(expected) + 1))
    assert result[0].final_score == pytest.approx(0.8)


def test_empty_candidates():
    fake = FakeComponents()
    fake.generate = lambda objects, context: []
    pipeline = VocabularyRankingPipeline(fake, fake, fake, fake, fake, UnitIntervalNormalizer())
    assert pipeline.run(object(), RankingConfig("A1", 5)) == []
