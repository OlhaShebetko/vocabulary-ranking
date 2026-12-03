"""Protected experiment tuning entry points; test data are never accepted."""
from collections.abc import Callable, Mapping
from typing import Generic, TypeVar
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import csv
import json
import random
from statistics import mean

from .splitting import dataset_fingerprint

from ..config import RankingWeights
from ..criteria.evaluator import CriterionMatrix
from ..ranking.normalization import ScoreNormalizer
from .schema import DataLeakageError, DatasetPartition, require_development

T = TypeVar("T")


def reject_frozen_study(output_dir: str | Path) -> None:
    """Persist the tuning boundary across new tuner instances and restarts."""
    directory = Path(output_dir)
    markers = (directory / "final_frozen_config.json", directory / "final_config.json",
               directory.parent / "final_config.json", directory.parent / "final/config.json")
    if any(path.exists() for path in markers):
        raise DataLeakageError("Study is already frozen; tuning is forbidden in this output directory")


class DevelopmentOnlyTuner(Generic[T]):
    """Wrap weight/threshold/hyperparameter/model/ablation tuning callbacks.

    No optimization algorithm is invented here. fit() checks role and split
    before invoking the operation, which receives only the development partition.
    """
    def __init__(self, operation: Callable[[DatasetPartition],T]) -> None:
        self._operation = operation

    def fit(self, data: DatasetPartition) -> T:
        return self._operation(require_development(data))


@dataclass(frozen=True)
class WeightSearchConfig:
    """Seeded simplex search; trials exclude equal/expert reference evaluations."""
    search_strategy: str = "dirichlet"
    number_of_trials: int = 100
    random_seed: int = 42
    k: int = 5
    cv_folds: int = 1
    dirichlet_alpha: float = 1.0

    def __post_init__(self):
        if self.search_strategy not in ("dirichlet", "random_simplex"):
            raise ValueError("search_strategy must be dirichlet or random_simplex")
        for name in ("number_of_trials", "k", "cv_folds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be an integer")
        if isinstance(self.dirichlet_alpha, bool) or not isinstance(self.dirichlet_alpha, (int, float)) or not isfinite(self.dirichlet_alpha) or self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be finite and positive")


@dataclass(frozen=True)
class WeightSearchTrial:
    trial: int
    kind: str
    weights: RankingWeights
    development_score: float
    fold_scores: tuple[float, ...]


@dataclass(frozen=True)
class WeightOptimizationResult:
    best_weights: RankingWeights
    best_development_score: float
    trials: tuple[WeightSearchTrial, ...]
    config: WeightSearchConfig
    dataset_fingerprint: str
    development_sample_ids: tuple[str, ...]

    def freeze(self, pipeline, development):
        """Freeze the selected weights after explicitly applying them to pipeline."""
        require_development(development)
        if (dataset_fingerprint(development.dataset) != self.dataset_fingerprint or
                tuple(sorted(s.sample_id for s in development.samples)) != self.development_sample_ids):
            raise DataLeakageError("Freeze requires the same optimization development partition")
        if pipeline.weights != self.best_weights:
            raise ValueError("Apply best_weights to pipeline before freezing")
        from ..evaluation.experiments import FrozenExperimentConfiguration
        return FrozenExperimentConfiguration.from_development(
            pipeline, development, k=self.config.k, random_seed=self.config.random_seed)


class WeightOptimizer(DevelopmentOnlyTuner[RankingWeights]):
    """Maximize mean development NDCG@K over nonnegative unit-sum weights.

    Dirichlet uses normalized Gamma(alpha,1) draws. random_simplex uses sorted
    uniform cuts (uniform Dirichlet(1) simplex distribution). A local seeded RNG
    avoids altering global random state. Equal/expert weights are evaluated first;
    exact objective ties prefer the earlier trial, deterministically.

    Only precomputed matrices are ranked: no model inference per weight trial.
    CV partitions are entirely inside development. With fitted normalization or
    other learned preprocessing, supply fold_matrix_builder(train, validation)
    to fit on each fold's training subset and return validation matrices. It is
    called once per fold, never once per trial. An already test-fitted matrix
    cannot be detected from numeric scores alone; callers must use protected
    dataset fitting APIs. Legacy development-only callbacks remain supported.
    """
    def __init__(self, operation=None, *, config=None, initial_weights=None, output_dir="results/tuning"):
        if operation is not None and not callable(operation):
            raise TypeError("operation must be callable")
        self._operation = operation
        self.config = config if config is not None else WeightSearchConfig()
        if not isinstance(self.config, WeightSearchConfig):
            raise TypeError("config must be WeightSearchConfig")
        self.initial_weights = initial_weights if initial_weights is not None else RankingWeights()
        if not isinstance(self.initial_weights, RankingWeights):
            raise TypeError("initial_weights must be RankingWeights")
        self.output_dir = Path(output_dir)

    def fit(self, data, matrices_by_sample=None, *, fold_matrix_builder=None):
        require_development(data)  # guard before callbacks, matrices, or any I/O
        reject_frozen_study(self.output_dir)
        if self._operation is not None:
            if matrices_by_sample is not None or fold_matrix_builder is not None:
                raise ValueError("Legacy callback cannot be combined with matrix search")
            return self._operation(data)
        return self.optimize(data, matrices_by_sample, fold_matrix_builder=fold_matrix_builder)

    @staticmethod
    def _validate_matrices(partition, matrices):
        if not isinstance(matrices, Mapping) or set(matrices) != {s.sample_id for s in partition.samples}:
            raise DataLeakageError("Search requires exactly the supplied development sample IDs")
        for sample in partition.samples:
            matrix = matrices[sample.sample_id]
            if not isinstance(matrix, CriterionMatrix):
                raise ValueError("Search requires CriterionMatrix values")
            if Path(matrix.image_source).resolve() != sample.image or matrix.target_level != sample.target_level:
                raise DataLeakageError("Matrix image/target does not match development sample")
            matrix.as_values(normalized=True)
        return matrices

    def optimize(self, data, matrices_by_sample=None, *, fold_matrix_builder=None):
        require_development(data)
        reject_frozen_study(self.output_dir)
        if not data.samples:
            raise ValueError("Cannot optimize on empty development")
        config = self.config
        image_groups = {}
        for sample in data.samples:
            image_groups.setdefault(sample.group_id or str(sample.image), []).append(sample)
        if config.cv_folds > len(image_groups):
            raise ValueError("cv_folds exceeds development sample count")
        from .schema import DatasetPartition, Split
        from ..ranking.ranker import WeightedSumRanker
        from ..evaluation.metrics import ndcg_at_k
        samples = sorted(data.samples, key=lambda s: s.sample_id)
        fold_rng = random.Random(config.random_seed)
        groups = [sorted(image_groups[key], key=lambda s: s.sample_id) for key in sorted(image_groups)]
        fold_rng.shuffle(groups)
        folds = [[sample for group in groups[i::config.cv_folds] for sample in group] for i in range(config.cv_folds)]
        prepared = []
        if fold_matrix_builder is not None and config.cv_folds == 1:
            raise ValueError("fold_matrix_builder requires cv_folds >= 2")
        if fold_matrix_builder is None:
            matrices_by_sample = self._validate_matrices(data, matrices_by_sample)
            if config.cv_folds > 1 and any((m.normalization_parameters or {}).get("strategy") == "min-max"
                                          for m in matrices_by_sample.values()):
                raise DataLeakageError("CV min-max must be fitted separately within each training fold")
        elif matrices_by_sample is not None:
            raise ValueError("Supply matrices or fold_matrix_builder, not both")
        for fold in folds:
            validation = DatasetPartition(data.dataset, Split.DEVELOPMENT, tuple(fold))
            if fold_matrix_builder is None:
                matrices = {s.sample_id: matrices_by_sample[s.sample_id] for s in fold}
            else:
                ids = {s.sample_id for s in fold}
                training = DatasetPartition(data.dataset, Split.DEVELOPMENT,
                                            tuple(s for s in samples if s.sample_id not in ids))
                matrices = self._validate_matrices(validation, fold_matrix_builder(training, validation))
            prepared.append((validation, matrices))
        rng = random.Random(config.random_seed)
        candidates = [("equal", RankingWeights(.2, .2, .2, .2, .2)), ("initial", self.initial_weights)]
        names = ("visual", "semantic", "cefr", "educational", "context")
        for _ in range(config.number_of_trials):
            if config.search_strategy == "dirichlet":
                draws = [rng.gammavariate(config.dirichlet_alpha, 1.0) for _ in names]
                total = sum(draws)
                if total == 0:
                    raise ValueError("Dirichlet draws underflowed; choose a larger alpha")
                values = [v / total for v in draws]
            else:
                cuts = [0.0, *sorted(rng.random() for _ in range(4)), 1.0]
                values = [right-left for left, right in zip(cuts, cuts[1:])]
            candidates.append(("search", RankingWeights(**dict(zip(names, values)))))
        trials = []
        for index, (kind, weights) in enumerate(candidates):
            ranker = WeightedSumRanker(weights)
            all_scores, fold_scores = [], []
            for validation, matrices in prepared:
                scores = [ndcg_at_k([w.word for w in ranker.rank_matrix(matrices[s.sample_id])],
                                    s.reference_relevance, config.k) for s in validation.samples]
                all_scores.extend(scores)
                fold_scores.append(mean(scores))
            trials.append(WeightSearchTrial(index, kind, weights, mean(all_scores), tuple(fold_scores)))
        best = max(trials, key=lambda trial: trial.development_score)
        result = WeightOptimizationResult(best.weights, best.development_score, tuple(trials), config,
                                          dataset_fingerprint(data.dataset),
                                          tuple(sorted(s.sample_id for s in data.samples)))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "weight_search.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("trial", "kind", *names, "ndcg", "fold_scores", "K",
                                    "dataset", "dataset_version", "split", "random_seed", "search_strategy"))
            writer.writeheader()
            for trial in trials:
                writer.writerow({"trial": trial.trial, "kind": trial.kind, **trial.weights.as_dict(),
                                 "ndcg": trial.development_score, "fold_scores": json.dumps(trial.fold_scores),
                                 "K": config.k, "dataset": data.dataset.metadata.dataset_name,
                                 "dataset_version": data.dataset.metadata.dataset_version,
                                 "split": data.split.value, "random_seed": config.random_seed,
                                 "search_strategy": config.search_strategy})
        inference_records = [m.scorer_provenance.get("inference", {"status": "precomputed_without_inference_metadata"})
                             for _, matrices in prepared for m in matrices.values()]
        # Deduplicate runtime records across samples and preserve different CV backends.
        inference_records = list({json.dumps(record, sort_keys=True): record for record in inference_records}.values())
        metadata = {"inference": inference_records, "weights": result.best_weights.as_dict(), "optimization_metric": f"NDCG@{config.k}",
                    "K": config.k, "dataset": data.dataset.metadata.dataset_name,
                    "dataset_version": data.dataset.metadata.dataset_version, "split": data.split.value,
                    "random_seed": config.random_seed, "search_strategy": config.search_strategy,
                    "number_of_trials": config.number_of_trials, "cv_folds": config.cv_folds,
                    "dirichlet_alpha": config.dirichlet_alpha, "best_development_score": result.best_development_score,
                    "selected_kind": best.kind, "dataset_fingerprint": result.dataset_fingerprint,
                    "development_sample_ids": result.development_sample_ids}
        (self.output_dir / "best_weights.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return result


def fit_normalizer_on_development(normalizer: ScoreNormalizer, data: DatasetPartition,
                                  matrices_by_sample: Mapping[str,CriterionMatrix]) -> ScoreNormalizer:
    """Fit only development matrices with exact sample-ID coverage.

    Test/foreign sample keys are rejected before touching fitted parameters.
    Dataset membership is explicit rather than inferred from array ordering.
    """
    require_development(data)
    ids = [sample.sample_id for sample in data.samples]
    if set(matrices_by_sample) != set(ids):
        raise DataLeakageError("Normalization fit requires exactly development sample IDs")
    return normalizer.fit([matrices_by_sample[sample_id] for sample_id in ids])
