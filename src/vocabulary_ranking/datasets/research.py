"""Unified, immutable research parameters and development-only configuration search."""
from dataclasses import dataclass, field, replace
import csv
import json
from pathlib import Path
from statistics import mean
from types import MappingProxyType

from .. import config as settings
from ..criteria.evaluator import CRITERIA
from ..ranking.normalization import ScoreNormalizer, CriterionRange
from .schema import require_development, DataLeakageError
from .splitting import dataset_fingerprint


@dataclass(frozen=True)
class ExperimentConfig:
    """Existing component parameters plus fixed evaluation/reproducibility settings.

    No candidate-filter threshold exists in the current generator, so none is
    invented here. normalization_ranges stores development-fitted parameters.
    """
    cefr_lexicon: Path
    lexical_statistics: Path
    detector: settings.DetectorConfig = field(default_factory=settings.DetectorConfig)
    context: settings.ContextConfig = field(default_factory=settings.ContextConfig)
    semantic: settings.SemanticRelevanceConfig = field(default_factory=settings.SemanticRelevanceConfig)
    visual: settings.VisualRelevanceConfig = field(default_factory=settings.VisualRelevanceConfig)
    cefr: settings.CEFRScoringConfig = field(default_factory=settings.CEFRScoringConfig)
    educational: settings.EducationalValueConfig = field(default_factory=settings.EducationalValueConfig)
    contextual: settings.ContextualSuitabilityConfig = field(default_factory=settings.ContextualSuitabilityConfig)
    weights: settings.RankingWeights = field(default_factory=settings.RankingWeights)
    normalization_strategy: str = "identity"
    normalization_constant_score: float = 0.0
    normalization_ranges: tuple[tuple[str, float, float], ...] = ()
    k: int = 5
    random_seed: int = 42

    def __post_init__(self):
        for name in ("cefr_lexicon", "lexical_statistics"):
            object.__setattr__(self, name, Path(getattr(self, name)).resolve())
        classes = {"detector": settings.DetectorConfig, "context": settings.ContextConfig,
                   "semantic": settings.SemanticRelevanceConfig, "visual": settings.VisualRelevanceConfig,
                   "cefr": settings.CEFRScoringConfig, "educational": settings.EducationalValueConfig,
                   "contextual": settings.ContextualSuitabilityConfig, "weights": settings.RankingWeights}
        for name, cls in classes.items():
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} must be {cls.__name__}")
        settings.RankingConfig("A1", self.k, self.weights)
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be an integer")
        ScoreNormalizer(self.normalization_strategy, constant_score=self.normalization_constant_score)
        ranges = tuple(sorted(tuple(row) for row in self.normalization_ranges))
        if ranges:
            if any(len(r) != 3 for r in ranges):
                raise ValueError("Normalization ranges must contain criterion/minimum/maximum")
            if self.normalization_strategy != "min-max" or {r[0] for r in ranges} != set(CRITERIA) or len(ranges) != 5:
                raise ValueError("Ranges require min-max and exactly five criteria")
            from math import isfinite
            if any(len(r) != 3 or not isfinite(r[1]) or not isfinite(r[2]) or r[1] > r[2] for r in ranges):
                raise ValueError("Invalid normalization ranges")
        object.__setattr__(self, "normalization_ranges", ranges)

    def to_dict(self):
        from ..evaluation.experiments import _plain
        return _plain(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        classes = {"detector": settings.DetectorConfig, "context": settings.ContextConfig,
                   "semantic": settings.SemanticRelevanceConfig, "visual": settings.VisualRelevanceConfig,
                   "cefr": settings.CEFRScoringConfig, "educational": settings.EducationalValueConfig,
                   "contextual": settings.ContextualSuitabilityConfig, "weights": settings.RankingWeights}
        for name, component in classes.items():
            if name in data:
                values = dict(data[name])
                if name in ("visual", "contextual") and "weights" in values:
                    weight_cls = settings.VisualRelevanceWeights if name == "visual" else settings.ContextualSuitabilityWeights
                    values["weights"] = weight_cls(**values["weights"])
                data[name] = component(**values)
        return cls(**data)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_frozen(cls, frozen):
        return cls.from_dict(frozen.configuration["experiment_config"])

    def normalizer(self):
        normalizer = ScoreNormalizer(self.normalization_strategy, constant_score=self.normalization_constant_score)
        if self.normalization_ranges:
            normalizer._ranges = MappingProxyType({name: CriterionRange(low, high)
                                                   for name, low, high in self.normalization_ranges})
        return normalizer

    def build_pipeline(self):
        from ..pipeline.service import VocabularyRankingPipeline
        return VocabularyRankingPipeline.from_local_resources(
            self.cefr_lexicon, self.lexical_statistics, detector_config=self.detector,
            context_config=self.context, semantic_config=self.semantic, visual_config=self.visual,
            cefr_config=self.cefr, educational_config=self.educational, contextual_config=self.contextual,
            weights=self.weights, normalizer=self.normalizer())


@dataclass(frozen=True)
class ConfigurationTrial:
    index: int
    config: ExperimentConfig
    development_score: float


@dataclass(frozen=True)
class SelectedExperiment:
    config: ExperimentConfig
    development_score: float
    trials: tuple[ConfigurationTrial, ...]


class HyperparameterTuner:
    """Explicit candidate-config search on Dataset A development only.

    Objective = mean NDCG@5. Configurations are supplied before evaluation; no
    hidden parameters or test selection. Models are created once per config,
    not per sample. Min-max fitting uses only this development partition.
    Equal scores prefer the earlier candidate. This tuner closes after freeze.
    """
    def __init__(self, *, pipeline_factory=None, output_dir="results/tuning"):
        self.pipeline_factory = pipeline_factory or (lambda config: config.build_pipeline())
        self.output_dir = Path(output_dir)
        self._selected = None
        self._pipeline = None
        self._origin = None
        self._frozen = False
        self._selection_snapshot = None

    def search(self, development, configurations):
        require_development(development)
        if self._frozen:
            raise DataLeakageError("Tuning lifecycle is closed after freeze; final evaluation cannot retune")
        from .tuning import reject_frozen_study
        reject_frozen_study(self.output_dir)
        if not development.samples:
            raise ValueError("Cannot tune empty development")
        configurations = tuple(configurations)
        if not configurations or any(not isinstance(c, ExperimentConfig) for c in configurations):
            raise ValueError("Provide nonempty ExperimentConfig candidates")
        if any(c.k != 5 for c in configurations):
            raise ValueError("Unified tuning objective is NDCG@5")
        if any(c.normalization_ranges for c in configurations):
            raise DataLeakageError("Tuning must fit normalization on current development, not supplied ranges")
        from ..evaluation.metrics import ndcg_at_k
        from ..ranking.ranker import WeightedSumRanker
        from .tuning import fit_normalizer_on_development
        trials, best_pipeline = [], None
        inference_trials = []
        for index, config in enumerate(configurations):
            # Identity exposes the bounded raw criteria; min-max is fitted later.
            pipeline = self.pipeline_factory(replace(config, normalization_strategy="identity"))
            checkpoint = getattr(pipeline, "_inference_checkpoints", None)
            if checkpoint is not None: checkpoint.report_partition(pipeline, development, "development")
            from .image_audit import rank_sample
            matrices = {s.sample_id: rank_sample(pipeline, s, development.dataset.metadata.dataset_name, "development", 5).criterion_matrix
                        for s in development.samples}
            normalizer = config.normalizer()
            if config.normalization_strategy == "min-max":
                fit_normalizer_on_development(normalizer, development, matrices)
            pipeline.normalizer = normalizer
            fitted = replace(config, normalization_ranges=tuple(
                (name, limits.minimum, limits.maximum) for name, limits in (normalizer.fitted_ranges or {}).items()))
            ranker = WeightedSumRanker(config.weights)
            scores = [ndcg_at_k([w.word for w in ranker.rank_matrix(normalizer.transform(matrices[s.sample_id]))],
                                s.reference_relevance, 5) for s in development.samples]
            from ..inference.runtime import pipeline_inference_metadata
            inference_trials.append({"trial": index, "inference": pipeline_inference_metadata(pipeline)})
            trial = ConfigurationTrial(index, fitted, mean(scores))
            if not trials or trial.development_score > max(t.development_score for t in trials):
                best_pipeline = pipeline
            trials.append(trial)
        best = max(trials, key=lambda t: t.development_score)
        self._selected = SelectedExperiment(best.config, best.development_score, tuple(trials))
        self._pipeline = best_pipeline
        self._origin = (dataset_fingerprint(development.dataset), tuple(sorted(s.sample_id for s in development.samples)))
        from ..evaluation.experiments import FrozenExperimentConfiguration
        self._selection_snapshot = FrozenExperimentConfiguration.from_development(
            best_pipeline, development, k=5, random_seed=best.config.random_seed)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "hyperparameter_search.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("trial", "configuration", "dataset", "dataset_version",
                                    "split", "metric", "K", "score", "random_seed"))
            writer.writeheader()
            for trial in trials:
                writer.writerow({"trial": trial.index, "configuration": json.dumps(trial.config.to_dict(), sort_keys=True),
                                 "dataset": development.dataset.metadata.dataset_name,
                                 "dataset_version": development.dataset.metadata.dataset_version,
                                 "split": development.split.value, "metric": "NDCG@5", "K": 5,
                                 "score": trial.development_score, "random_seed": trial.config.random_seed})
        (self.output_dir / "hyperparameter_search.metadata.json").write_text(
            json.dumps(inference_trials, indent=2, allow_nan=False) + "\n")
        return self._selected

    def freeze(self, development):
        require_development(development)
        if self._selected is None:
            raise ValueError("Select configuration on development before freeze")
        origin = (dataset_fingerprint(development.dataset), tuple(sorted(s.sample_id for s in development.samples)))
        if origin != self._origin:
            raise DataLeakageError("Freeze requires the same tuning development partition")
        self._selection_snapshot.assert_matches(self._pipeline)
        from ..evaluation.experiments import FrozenExperimentConfiguration, _canonical
        selected = self._selected.config
        frozen = FrozenExperimentConfiguration.from_development(
            self._pipeline, development, k=5, random_seed=selected.random_seed)
        payload = frozen.configuration
        payload["experiment_config"] = selected.to_dict()
        frozen = FrozenExperimentConfiguration(_canonical(payload))
        frozen.save(self.output_dir / "final_frozen_config.json")
        self._frozen = True
        return frozen

    @property
    def selected_pipeline(self):
        if self._selected is None:
            raise ValueError("No selected pipeline")
        return self._pipeline
