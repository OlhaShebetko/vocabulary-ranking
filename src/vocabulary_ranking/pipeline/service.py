"""Dependency-injected orchestration; no model loading or I/O side effects."""
from dataclasses import asdict, dataclass, field, is_dataclass, replace
import logging
from pathlib import Path
from time import perf_counter
from typing import Callable, TypeVar
from ..config import RankingConfig, RankingWeights
from ..context.interfaces import ContextAnalyzer
from ..criteria.interfaces import CandidateScorer
from ..models import RankedWord
from ..ranking.ranker import WeightedSumRanker, top_k as take_top_k
from ..ranking.strategies import create_ranker
from ..criteria.evaluator import MultiCriteriaEvaluator
from ..vision.image import ImageData
from .result import RankingInputMetadata, RankingResult
from ..ranking.normalization import ScoreNormalizer
from ..vision.interfaces import ImagePreprocessor, ObjectDetector
from ..vocabulary.interfaces import VocabularyGenerator


logger = logging.getLogger(__name__)
T = TypeVar("T")


def _stage(name: str, operation: Callable[[], T], timings: dict[str, float]) -> T:
    started = perf_counter()
    completed = False
    try:
        result = operation()
        completed = True
        return result
    except Exception:
        logger.exception("Pipeline stage failed: %s", name)
        raise
    finally:
        timings[name] = perf_counter() - started
        logger.info("Pipeline stage %s %s in %.6f s", name, "completed" if completed else "failed", timings[name])


def _settings(component: object) -> dict[str, object]:
    config = getattr(component, "config", None)
    return asdict(config) if config is not None and is_dataclass(config) and not isinstance(config, type) else {}


@dataclass
class VocabularyRankingPipeline:
    preprocessor: ImagePreprocessor
    detector: ObjectDetector
    context_analyzer: ContextAnalyzer
    generator: VocabularyGenerator
    scorer: CandidateScorer | MultiCriteriaEvaluator
    normalizer: ScoreNormalizer
    weights: RankingWeights = field(default_factory=RankingWeights)

    def rank_vocabulary(self, image_path: str | Path, target_cefr: str, top_k: int, *, ranking_method: str = "proposed") -> RankingResult:
        """Run all stages, preserving criterion explanations and configuration.

        This API requires a batch MultiCriteriaEvaluator and a matrix normalizer.
        Models live in injected components and are reused across calls. Min-max
        parameters must be fitted on training data beforehand; inference never fits.
        Exceptions are logged at their stage and re-raised without replacement.
        """
        config = RankingConfig(target_cefr, top_k, self.weights)
        return self._execute(image_path, config, ranking_method=ranking_method)

    def _execute(self, image_path: str | Path, config: RankingConfig, *, ranking_method: str = "proposed") -> RankingResult:
        ranker = create_ranker(ranking_method, config.weights)
        if not callable(getattr(self.scorer, "evaluate", None)):
            raise TypeError("rank_vocabulary requires a MultiCriteriaEvaluator")
        timings: dict[str, float] = {}
        started = perf_counter()
        prepared = _stage("load_preprocess", lambda: self.preprocessor.preprocess(image_path), timings)
        if not isinstance(prepared, ImageData):
            raise TypeError("Preprocessor must return ImageData")
        objects = _stage("detect_objects", lambda: self.detector.detect(prepared), timings)
        context = _stage("analyze_context", lambda: self.context_analyzer.analyze(prepared, objects), timings)
        candidates = _stage("generate_candidates", lambda: self.generator.generate(objects, context), timings)
        raw = _stage("calculate_criteria", lambda: self.scorer.evaluate(
            prepared, objects, context, candidates, config.target_level), timings)
        from ..inference.runtime import pipeline_inference_metadata
        raw = replace(raw, scorer_provenance={**raw.scorer_provenance, "inference": pipeline_inference_metadata(self)})
        normalized = _stage("normalize", lambda: self.normalizer.transform(raw), timings)
        ranked = _stage("weighted_aggregation_sort", lambda: ranker.rank_matrix(normalized), timings)
        selected = _stage("top_k", lambda: take_top_k(ranked, config.k), timings)
        timings["total"] = perf_counter() - started
        caption_backend = getattr(self.context_analyzer, "backend", None)
        configurations = {
            "detector": _settings(self.detector), "caption": _settings(caption_backend),
            "criteria": normalized.scorer_provenance,
            "normalization": normalized.normalization_parameters,
            "weights": config.weights.as_dict(),
            "ranking_method": ranking_method, "effective_weights": ranker.weights.as_dict(),
        }
        from ..inference.runtime import pipeline_inference_metadata
        configurations["inference"] = pipeline_inference_metadata(self)
        models = {}
        for name in ("detector", "caption"):
            model = configurations[name].get("model")
            if isinstance(model, str):
                models[name] = model
        semantic_config = normalized.scorer_provenance.get("semantic", {}).get("config", {})
        model = semantic_config.get("model")
        if isinstance(model, str):
            models["semantic"] = model
        return RankingResult(
            RankingInputMetadata(prepared.source_path, prepared.width, prepared.height, prepared.source_format),
            tuple(objects), context, tuple(candidates), tuple(selected), normalized, config,
            configurations, models, timings, ranking_method, ranker.weights,
        )

    def run(self, image: object, config: RankingConfig) -> list[RankedWord]:
        """Return ranked words; support both batch and legacy scalar evaluators."""
        if callable(getattr(self.scorer, "evaluate", None)):
            return list(self._execute(image, config).ranked_words)
        prepared = self.preprocessor.preprocess(image)
        objects = self.detector.detect(prepared)
        context = self.context_analyzer.analyze(prepared, objects)
        candidates = self.generator.generate(objects, context)
        raw = [self.scorer.score(c, prepared, objects, context, config.target_level)
               for c in candidates]
        normalized = self.normalizer.normalize(raw)
        if len(normalized) != len(candidates):
            raise ValueError("Normalizer must preserve candidate count")
        return WeightedSumRanker(config.weights).rank_top_k(
            [candidate.word for candidate in candidates], normalized, config.k)


    @classmethod
    def from_local_resources(cls, cefr_lexicon: str | Path, lexical_statistics: str | Path, *,
                             detector_config=None, context_config=None, semantic_config=None,
                             visual_config=None, cefr_config=None, educational_config=None,
                             contextual_config=None, weights: RankingWeights | None = None,
                             normalizer: ScoreNormalizer | None = None) -> "VocabularyRankingPipeline":
        """Wire local providers and lazy pretrained adapters; no dataset downloads.

        Supply validated corpus/CEFR files explicitly. Model weights may download
        at first inference unless local paths/local_files_only are configured.
        """
        from ..cefr.provider import LocalCEFRProvider
        from ..lexical.statistics import LocalLexicalStatisticsProvider
        from ..vision.preprocessing import PillowImagePreprocessor
        from ..vision.detection import YOLOObjectDetector
        from ..context.analyzer import CaptionContextAnalyzer
        from ..vocabulary.generator import VocabularyCandidateGenerator
        from ..criteria.visual import VisualRelevanceScorer
        from ..criteria.semantic import SemanticRelevanceScorer
        from ..criteria.cefr import CEFRSuitabilityScorer
        from ..criteria.educational import EducationalValueScorer
        from ..criteria.contextual import ContextualSuitabilityScorer
        evaluator = MultiCriteriaEvaluator(
            VisualRelevanceScorer(visual_config), SemanticRelevanceScorer(semantic_config),
            CEFRSuitabilityScorer(LocalCEFRProvider(cefr_lexicon), cefr_config),
            EducationalValueScorer(LocalLexicalStatisticsProvider(lexical_statistics), educational_config),
            ContextualSuitabilityScorer(contextual_config))
        return cls(PillowImagePreprocessor(), YOLOObjectDetector(detector_config),
                   CaptionContextAnalyzer(context_config), VocabularyCandidateGenerator(), evaluator,
                   normalizer if normalizer is not None else ScoreNormalizer(),
                   weights if weights is not None else RankingWeights())
