"""Immutable experiment datasets and role-aware partitions."""
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ..models import CEFRLevel


class DatasetValidationError(ValueError):
    pass


class DataLeakageError(DatasetValidationError):
    pass


class DatasetRole(str, Enum):
    DEVELOPMENT_SOURCE = "development_source"
    EXTERNAL_TEST = "external_test"
    FINAL_BLIND_HOLDOUT = "final_blind_holdout"


class Split(str, Enum):
    DEVELOPMENT = "development"
    INTERNAL_TEST = "internal_test"
    CROSS_DOMAIN_TEST = "cross_domain_test"
    FINAL_BLIND_HOLDOUT = "final_blind_holdout"


def text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{name} must be a nonempty string")
    return value.strip()


def word_key(word: str) -> str:
    return " ".join(text(word, "word").casefold().split())


@dataclass(frozen=True)
class DatasetMetadata:
    dataset_name: str
    dataset_version: str
    dataset_role: DatasetRole
    source: str
    number_of_samples: int

    def __post_init__(self) -> None:
        for name in ("dataset_name", "dataset_version", "source"):
            object.__setattr__(self, name, text(getattr(self, name), name))
        try:
            object.__setattr__(self, "dataset_role", DatasetRole(self.dataset_role))
        except ValueError as exc:
            raise DatasetValidationError("Invalid dataset_role") from exc
        if isinstance(self.number_of_samples, bool) or not isinstance(self.number_of_samples, int) or self.number_of_samples < 0:
            raise DatasetValidationError("number_of_samples must be a nonnegative integer")


@dataclass(frozen=True, init=False)
class ExperimentSample:
    sample_id: str
    image: Path
    target_level: CEFRLevel
    reference_vocabulary: tuple[str, ...]
    reference_relevance: Mapping[str, float]
    scene: str | None = None
    category: str | None = None
    group_id: str | None = None
    image_sha256: str | None = None
    reference_annotations: Mapping[str, object] | None = None
    annotation_status: str = "ready"

    ground_truth: Mapping[str, object] | None = None

    def __init__(self, sample_id, image, target_level, reference_vocabulary=(), reference_relevance=None,
                 scene=None, category=None, group_id=None, image_sha256=None, reference_annotations=None,
                 annotation_status="ready", ground_truth=None, *, expert_ranking=None, relevance=None):
        # Compatibility inputs only; serialized fields use reference terminology.
        values = locals().copy()
        values["reference_vocabulary"] = expert_ranking if expert_ranking is not None else reference_vocabulary
        values["reference_relevance"] = relevance if relevance is not None else ({} if reference_relevance is None else reference_relevance)
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, values[name])
        self.__post_init__()

    @property
    def expert_ranking(self):
        """Deprecated input/read alias; does not imply expert authorship."""
        return self.reference_vocabulary

    @property
    def relevance(self):
        return self.reference_relevance

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_id", text(self.sample_id, "sample_id"))
        if self.ground_truth is not None:
            if not isinstance(self.ground_truth, Mapping):
                raise DatasetValidationError("ground_truth must be a metadata mapping")
            object.__setattr__(self, "ground_truth", MappingProxyType(dict(self.ground_truth)))
        image = Path(self.image).resolve()
        if not image.is_file():
            raise DatasetValidationError(f"Image does not exist: {image}")
        object.__setattr__(self, "image", image)
        if self.group_id is not None:
            object.__setattr__(self, "group_id", text(self.group_id, "group_id"))
        if self.image_sha256 is not None:
            if self.image_sha256 != sha256(image.read_bytes()).hexdigest():
                raise DataLeakageError(f"Image SHA-256 mismatch: {self.sample_id}")
        if self.annotation_status not in {"ready", "pending_expert"}:
            raise DatasetValidationError("Invalid annotation_status")
        if self.reference_annotations is not None:
            if not isinstance(self.reference_annotations, Mapping):
                raise DatasetValidationError("reference_annotations must be a mapping")
            object.__setattr__(self, "reference_annotations", MappingProxyType(dict(self.reference_annotations)))
        try:
            object.__setattr__(self, "target_level", CEFRLevel(self.target_level))
        except ValueError as exc:
            raise DatasetValidationError(f"Invalid CEFR for {self.sample_id}") from exc
        if not isinstance(self.reference_vocabulary, (tuple, list)) or not isinstance(self.reference_relevance, Mapping):
            raise DatasetValidationError("reference_vocabulary must be a list and relevance a mapping")
        ranking = tuple(word_key(word) for word in self.reference_vocabulary)
        if len(set(ranking)) != len(ranking):
            raise DatasetValidationError(f"Duplicate reference words: {self.sample_id}")
        judgments = {}
        for word, grade in self.reference_relevance.items():
            word = word_key(word)
            if word in judgments:
                raise DatasetValidationError("Duplicate normalized relevance words")
            if isinstance(grade, bool) or not isinstance(grade, Real) or not isfinite(grade) or grade < 0:
                raise DatasetValidationError("Relevance must be finite and nonnegative")
            judgments[word] = float(grade)
        if set(ranking) != {word for word, grade in judgments.items() if grade > 0}:
            raise DatasetValidationError("reference_vocabulary must contain exactly positive-relevance words")
        if any(judgments[left] < judgments[right] for left, right in zip(ranking, ranking[1:])):
            raise DatasetValidationError("reference_vocabulary must follow descending relevance (ties allowed)")
        object.__setattr__(self, "reference_vocabulary", ranking)
        object.__setattr__(self, "reference_relevance", MappingProxyType(judgments))
        for name in ("scene", "category"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, text(getattr(self, name), name))


@dataclass(frozen=True)
class ExperimentDataset:
    metadata: DatasetMetadata
    samples: tuple[ExperimentSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, DatasetMetadata):
            raise DatasetValidationError("Dataset requires validated metadata")
        object.__setattr__(self, "samples", tuple(self.samples))
        if any(not isinstance(sample, ExperimentSample) for sample in self.samples):
            raise DatasetValidationError("Dataset requires validated ExperimentSample records")
        if len(self.samples) != self.metadata.number_of_samples:
            raise DatasetValidationError("number_of_samples does not match dataset contents")
        ids = [sample.sample_id for sample in self.samples]
        if len(set(ids)) != len(ids):
            raise DatasetValidationError("Duplicate sample_id")


@dataclass(frozen=True)
class DatasetPartition:
    dataset: ExperimentDataset
    split: Split
    samples: tuple[ExperimentSample, ...]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "split", Split(self.split))
        except ValueError as exc:
            raise DatasetValidationError("Invalid split") from exc
        object.__setattr__(self, "samples", tuple(self.samples))
        allowed = {
            DatasetRole.DEVELOPMENT_SOURCE: {Split.DEVELOPMENT, Split.INTERNAL_TEST},
            DatasetRole.EXTERNAL_TEST: {Split.CROSS_DOMAIN_TEST},
            DatasetRole.FINAL_BLIND_HOLDOUT: {Split.FINAL_BLIND_HOLDOUT},
        }
        if self.split not in allowed[self.dataset.metadata.dataset_role]:
            raise DataLeakageError("Dataset role and split are incompatible; final blind holdout cannot enter development")
        source = {sample.sample_id: sample for sample in self.dataset.samples}
        ids = [sample.sample_id for sample in self.samples]
        if len(set(ids)) != len(ids) or any(source.get(sample.sample_id) != sample for sample in self.samples):
            raise DatasetValidationError("Partition contains duplicate or foreign samples")


def require_development(partition: DatasetPartition) -> DatasetPartition:
    if not isinstance(partition, DatasetPartition) or partition.split != Split.DEVELOPMENT or partition.dataset.metadata.dataset_role != DatasetRole.DEVELOPMENT_SOURCE:
        raise DataLeakageError("Tuning requires Dataset A development split; internal/cross-domain test data are forbidden")
    require_evaluation_judgments(partition)
    return partition


def validate_independent_datasets(dataset_a: ExperimentDataset, dataset_b: ExperimentDataset) -> None:
    if dataset_a.metadata.dataset_role != DatasetRole.DEVELOPMENT_SOURCE or dataset_b.metadata.dataset_role != DatasetRole.EXTERNAL_TEST:
        raise DatasetValidationError("Expected Dataset A development_source and Dataset B external_test")
    validate_hash_independence(dataset_a, dataset_b)
    overlap = {sample.sample_id for sample in dataset_a.samples} & {sample.sample_id for sample in dataset_b.samples}
    if overlap:
        raise DataLeakageError(f"Dataset A/B sample_id overlap: {sorted(overlap)}")


def require_evaluation_judgments(partition: DatasetPartition) -> None:
    if any(s.annotation_status != "ready" for s in partition.samples):
        raise DatasetValidationError("Reference judgments are pending; metric evaluation requires an explicit independent reference")


def validate_hash_independence(dataset_a, dataset_b):
    # Legacy fixtures without recorded hashes retain their original behavior.
    if not any(s.image_sha256 for s in (*dataset_a.samples, *dataset_b.samples)):
        return
    def hashes(dataset):
        paths = {s.image for s in dataset.samples}
        return {sha256(path.read_bytes()).hexdigest() for path in paths}
    overlap = hashes(dataset_a) & hashes(dataset_b)
    if overlap:
        raise DataLeakageError(f"Dataset A/B image SHA-256 overlap: {sorted(overlap)}")
