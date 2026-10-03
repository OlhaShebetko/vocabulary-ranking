"""Dependency-injected orchestration; no model loading or I/O side effects."""
from dataclasses import dataclass
from ..config import RankingConfig
from ..context.interfaces import ContextAnalyzer
from ..criteria.interfaces import CandidateScorer
from ..models import RankedWord
from ..ranking.aggregation import weighted_sum
from ..ranking.normalization import ScoreNormalizer
from ..vision.interfaces import ImagePreprocessor, ObjectDetector
from ..vocabulary.interfaces import VocabularyGenerator


@dataclass
class VocabularyRankingPipeline:
    preprocessor: ImagePreprocessor
    detector: ObjectDetector
    context_analyzer: ContextAnalyzer
    generator: VocabularyGenerator
    scorer: CandidateScorer
    normalizer: ScoreNormalizer

    def run(self, image: object, config: RankingConfig) -> list[RankedWord]:
        prepared = self.preprocessor.preprocess(image)
        objects = self.detector.detect(prepared)
        context = self.context_analyzer.analyze(prepared, objects)
        candidates = self.generator.generate(objects, context)
        raw = [self.scorer.score(c, prepared, objects, context, config.target_level)
               for c in candidates]
        normalized = self.normalizer.normalize(raw)
        if len(normalized) != len(candidates):
            raise ValueError("Normalizer must preserve candidate count")
        entries = [(c.word, s, weighted_sum(s, config.weights))
                   for c, s in zip(candidates, normalized)]
        entries.sort(key=lambda entry: (-entry[2], entry[0]))
        return [RankedWord(word, scores, final, rank)
                for rank, (word, scores, final) in enumerate(entries[:config.k], start=1)]
