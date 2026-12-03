"""Independent normalization with explicit training fit and inference transform."""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real
from types import MappingProxyType

from ..criteria.evaluator import CRITERIA, CriterionMatrix
from ..models import CriterionScores, unit_interval


class NormalizerNotFittedError(ValueError):
    """Min-max requires explicit training fit before transform."""


@dataclass(frozen=True)
class CriterionRange:
    minimum: float
    maximum: float


class ScoreNormalizer:
    """Identity (default) or criterion-wise min-max with reusable fit parameters.

    fit(training) learns min/max from raw scores across training matrices only.
    transform(matrix) never refits, sorts, or mutates input. For min<max,
    y=clip((x-min)/(max-min),0,1). Clipping ensures unseen out-of-training-range
    observations remain bounded. For max=min, y=constant_score (default 0):
    training supplied no scale information, even for unseen distinct values.
    identity validates [0,1] and requires no fit. All inputs must be finite.

    fit_transform is an explicit convenience for training or per-matrix
    experiments; never use it on validation/test if fitting on training data.
    Empty min-max training raises without discarding previous fitted parameters.
    Unknown-policy scores are included as numeric observations; this component
    preserves missing flags and does not invent a missing-data imputation policy.
    """

    def __init__(self, strategy: str = "identity", *, constant_score: float = 0.0) -> None:
        if strategy not in ("identity", "min-max"):
            raise ValueError("strategy must be identity or min-max")
        unit_interval(constant_score, "constant_score")
        self._strategy = strategy
        self._constant_score = constant_score
        self._ranges: Mapping[str, CriterionRange] | None = None

    @property
    def strategy(self) -> str:
        return self._strategy

    @property
    def constant_score(self) -> float:
        """Configured output when a fitted criterion has zero range."""
        return self._constant_score

    @property
    def fitted_ranges(self) -> Mapping[str, CriterionRange] | None:
        """Immutable learned parameter snapshot, or None before min-max fit."""
        return self._ranges

    @staticmethod
    def _validate(row: Mapping[str, float]) -> dict[str, float]:
        if set(row) != set(CRITERIA):
            raise ValueError("Scores must contain exactly the five criteria")
        result = {}
        for name in CRITERIA:
            value = row[name]
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} must be finite numeric data")
            result[name] = float(value)
        return result

    def fit(self, training: CriterionMatrix | Iterable[CriterionMatrix]) -> "ScoreNormalizer":
        matrices = (training,) if isinstance(training, CriterionMatrix) else training
        minima = dict.fromkeys(CRITERIA, float("inf"))
        maxima = dict.fromkeys(CRITERIA, float("-inf"))
        count = 0
        for matrix in matrices:
            if not isinstance(matrix, CriterionMatrix):
                raise ValueError("fit expects CriterionMatrix instances")
            for row in matrix.rows:
                values = self._validate(row.raw_scores.as_dict())
                if self.strategy == "identity":
                    CriterionScores(**values)
                for name, value in values.items():
                    minima[name] = min(minima[name], value)
                    maxima[name] = max(maxima[name], value)
                count += 1
        if self.strategy == "min-max":
            if not count:
                raise ValueError("Cannot fit min-max on empty training data")
            self._ranges = MappingProxyType({name: CriterionRange(minima[name], maxima[name]) for name in CRITERIA})
        return self

    def normalize(self, scores: Sequence[Mapping[str, float]]) -> list[CriterionScores]:
        """Legacy pipeline adapter: apply existing parameters, never implicit fit."""
        if self.strategy == "min-max" and self._ranges is None:
            raise NormalizerNotFittedError("Call fit(training_matrices) before normalization")
        normalized = []
        for row in scores:
            values = self._validate(row)
            if self.strategy == "min-max":
                for name, value in values.items():
                    limits = self._ranges[name]
                    values[name] = self._constant_score if limits.maximum == limits.minimum else min(
                        1.0, max(0.0, (value-limits.minimum)/(limits.maximum-limits.minimum)))
            normalized.append(CriterionScores(**values))
        return normalized

    def transform(self, matrix: CriterionMatrix) -> CriterionMatrix:
        """Return a new matrix preserving raw scores, metadata, and candidate order."""
        if not isinstance(matrix, CriterionMatrix):
            raise ValueError("transform expects CriterionMatrix")
        values = self.normalize([row.raw_scores.as_dict() for row in matrix.rows])
        metadata = {"strategy": self.strategy, "constant_score": self._constant_score,
                    "out_of_range": "clip", "ranges": {
                        name: {"minimum": limits.minimum, "maximum": limits.maximum}
                        for name, limits in (self._ranges or {}).items()}}
        return replace(matrix, rows=tuple(replace(row, normalized_scores=value)
                       for row, value in zip(matrix.rows, values)), normalization_parameters=metadata)

    def fit_transform(self, training: CriterionMatrix) -> CriterionMatrix:
        return self.fit(training).transform(training)


class UnitIntervalNormalizer(ScoreNormalizer):
    """Backward-compatible identity normalizer used by the existing pipeline."""
