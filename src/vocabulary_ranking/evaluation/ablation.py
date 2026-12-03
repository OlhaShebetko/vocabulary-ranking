"""Criterion ablation with development-only selection and frozen test evaluation."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev

from ..config import RankingWeights
from ..datasets import DataLeakageError, DatasetPartition, Split, require_development
from ..datasets.splitting import dataset_fingerprint
from ..datasets.schema import require_evaluation_judgments
from ..ranking.ranker import WeightedSumRanker
from .experiments import (FrozenExperimentConfiguration, FrozenConfigurationError,
                          _canonical, _git_commit, _write_csv)
from .metrics import precision_at_k, recall_at_k, ndcg_at_k, average_precision, f1_at_k

CRITERION_ORDER = ("visual", "semantic", "cefr", "educational", "context")
ABLATION_CRITERIA = (
    ("M1", CRITERION_ORDER[:1]), ("M2", CRITERION_ORDER[:2]),
    ("M3", CRITERION_ORDER[:3]), ("M4", CRITERION_ORDER[:4]),
    ("Proposed", CRITERION_ORDER),
)


@dataclass(frozen=True)
class AblationConfiguration:
    name: str
    active_criteria: tuple[str, ...]
    weights: RankingWeights


def build_ablation_configurations(weights: RankingWeights) -> tuple[AblationConfiguration, ...]:
    """For active set A, w'_i=w_i/sum_{j in A}(w_j); otherwise w'_i=0.

    Ratios among active criteria are preserved. Zero active mass is undefined
    and raises, rather than inventing replacement weights. Proposed retains the
    original weights exactly. No weights are optimized from observed metrics.
    """
    values = weights.as_dict()
    variants = []
    for name, active in ABLATION_CRITERIA:
        total = sum(values[key] for key in active)
        if total <= 0:
            raise ValueError(f"{name} has zero active weight mass")
        adjusted = weights if name == "Proposed" else RankingWeights(**{
            key: values[key] / total if key in active else 0.0 for key in CRITERION_ORDER})
        variants.append(AblationConfiguration(name, active, adjusted))
    return tuple(variants)


@dataclass(frozen=True)
class AblationReport:
    metadata: dict
    per_sample: tuple[dict, ...]
    summary: tuple[dict, ...]


SUMMARY_FIELDS = ("phase", "configuration", "active_criteria", "weights", "dataset",
                  "dataset_version", "split", "K", "ndcg", "precision", "recall", "map",
                  "std_ndcg", "std_precision", "std_recall", "std_ap", "n_samples",
                  "configuration_hash", "ablation_hash", "f1", "std_f1")
PER_SAMPLE_FIELDS = ("phase", "configuration", "active_criteria", "weights", "dataset",
                     "dataset_version", "split", "K", "sample_id", "candidate_count",
                     "ndcg", "precision", "recall", "average_precision",
                     "configuration_hash", "ablation_hash", "f1")


class AblationStudyRunner:
    """Evaluate a predeclared M1..M4/Proposed suite, never select a winner.

    Default primary metric is NDCG@5 (freeze K=5); P/R use the same frozen K.
    MAP averages full-ranking AP. Every variant ranks one shared, normalized
    matrix per sample using the existing weighted ranker and tie-breaking.
    No scorer/normalizer is refitted and pipeline weights are never assigned.
    Population std uses ddof=0; empty splits yield missing means and count 0.
    Test phases are evaluation-only. Once test outputs exist, further development
    analysis in that study directory is forbidden; use development before tests.
    """

    def __init__(self, pipeline, configuration: FrozenExperimentConfiguration, *, output_dir="results/ablation"):
        configuration.assert_matches(pipeline)
        self.pipeline = pipeline
        self.configuration = configuration
        self.output_dir = Path(output_dir)
        self.variants = build_ablation_configurations(
            RankingWeights(**configuration.configuration["pipeline"]["weights"]))
        self._suite_json = _canonical([
            {"name": v.name, "active_criteria": v.active_criteria, "weights": v.weights.as_dict()}
            for v in self.variants])
        self.ablation_hash = hashlib.sha256(_canonical({
            "configuration_hash": configuration.configuration_hash,
            "suite": json.loads(self._suite_json), "metrics": "NDCG/P/R@K;full AP;ddof=0"
        }).encode()).hexdigest()
        self._test_started = False

    @classmethod
    def for_development(cls, pipeline, development, *, k=5, random_seed=42, output_dir="results/ablation"):
        """Snapshot chosen development parameters; this is not an optimizer."""
        frozen = FrozenExperimentConfiguration.from_development(
            pipeline, development, k=k, random_seed=random_seed)
        return cls(pipeline, frozen, output_dir=output_dir)

    def run_development(self, partition):
        return self.run(partition, phase=Split.DEVELOPMENT)

    def run_internal_test(self, partition):
        return self.run(partition, phase=Split.INTERNAL_TEST)

    def run_cross_domain_test(self, partition):
        return self.run(partition, phase=Split.CROSS_DOMAIN_TEST)

    def _guard(self, partition, phase):
        if phase == Split.FINAL_BLIND_HOLDOUT:
            raise DataLeakageError("Final blind holdout is sealed; ablation/model selection is forbidden")
        if not isinstance(partition, DatasetPartition) or partition.split != phase:
            raise DataLeakageError("Ablation phase must match the validated dataset split")
        require_evaluation_judgments(partition)
        origin = self.configuration.configuration["development_origin"]
        ids = {s.sample_id for s in partition.samples}
        if phase in (Split.DEVELOPMENT, Split.INTERNAL_TEST):
            if dataset_fingerprint(partition.dataset) != origin["dataset_fingerprint"]:
                raise DataLeakageError("Development/internal ablation requires the frozen Dataset A")
            development_ids = set(origin["development_sample_ids"])
            if phase == Split.DEVELOPMENT:
                require_development(partition)
                if not ids <= development_ids:
                    raise DataLeakageError("Development ablation contains held-out samples")
            elif ids & development_ids:
                raise DataLeakageError("Internal test overlaps development")
        elif {s.sample_id for s in partition.dataset.samples} & set(origin["dataset_sample_ids"]):
            raise DataLeakageError("Cross-domain Dataset B overlaps Dataset A")
        if phase == Split.CROSS_DOMAIN_TEST and origin.get("dataset_image_sha256"):
            hashes = {hashlib.sha256(path.read_bytes()).hexdigest() for path in {s.image for s in partition.dataset.samples}}
            if hashes & set(origin["dataset_image_sha256"]):
                raise DataLeakageError("Cross-domain ablation images overlap Dataset A")
        self._assert_frozen()
        test_outputs_exist = any((self.output_dir / f"{p.value}.metadata.json").exists()
                                 for p in (Split.INTERNAL_TEST, Split.CROSS_DOMAIN_TEST))
        if phase == Split.DEVELOPMENT and (self._test_started or test_outputs_exist):
            raise DataLeakageError("Development/model selection is closed after test evaluation starts")
        for p in Split:
            path = self.output_dir / f"{p.value}.metadata.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8"))["ablation_hash"] != self.ablation_hash:
                raise FrozenConfigurationError("Existing study uses another frozen suite; choose another output_dir")

    def _assert_frozen(self):
        self.configuration.assert_matches(self.pipeline)
        if _canonical([{"name": v.name, "active_criteria": v.active_criteria,
                        "weights": v.weights.as_dict()} for v in self.variants]) != self._suite_json:
            raise FrozenConfigurationError("Ablation suite was changed after freezing")

    def run(self, partition: DatasetPartition, *, phase):
        phase = Split(phase)
        self._guard(partition, phase)
        if phase != Split.DEVELOPMENT:
            self._test_started = True
        k = self.configuration.configuration["K"]
        common = {"phase": phase.value, "dataset": partition.dataset.metadata.dataset_name,
                  "dataset_version": partition.dataset.metadata.dataset_version, "split": partition.split.value,
                  "K": k, "configuration_hash": self.configuration.configuration_hash,
                  "ablation_hash": self.ablation_hash}
        checkpoint = getattr(self.pipeline, "_inference_checkpoints", None)
        if checkpoint is not None: checkpoint.report_partition(self.pipeline, partition, phase.value)
        rows = []
        for sample in partition.samples:
            self._assert_frozen()
            from ..datasets.image_audit import rank_sample
            result = rank_sample(self.pipeline, sample, partition.dataset.metadata.dataset_name, phase.value, k)
            self._assert_frozen()
            for variant in self.variants:
                ranked = WeightedSumRanker(variant.weights).rank_matrix(result.criterion_matrix)
                words = [item.word for item in ranked]
                rows.append({**common, "configuration": variant.name,
                             "active_criteria": _canonical(variant.active_criteria),
                             "weights": _canonical(variant.weights.as_dict()),
                             "sample_id": sample.sample_id, "candidate_count": len(words),
                             "ndcg": ndcg_at_k(words, sample.reference_relevance, k),
                             "precision": precision_at_k(words, sample.reference_relevance, k),
                             "recall": recall_at_k(words, sample.reference_relevance, k),
                             "f1": f1_at_k(words, sample.reference_relevance, k),
                             "average_precision": average_precision(words, sample.reference_relevance)})
        summary = []
        for variant in self.variants:
            selected = [row for row in rows if row["configuration"] == variant.name]
            row = {**common, "configuration": variant.name,
                   "active_criteria": _canonical(variant.active_criteria),
                   "weights": _canonical(variant.weights.as_dict()), "n_samples": len(selected)}
            for metric, label, std in (("ndcg", "ndcg", "std_ndcg"),
                                      ("precision", "precision", "std_precision"),
                                      ("recall", "recall", "std_recall"),
                                      ("f1", "f1", "std_f1"),
                                      ("average_precision", "map", "std_ap")):
                values = [s[metric] for s in selected]
                row[label] = mean(values) if values else None
                row[std] = pstdev(values) if values else None
            summary.append(row)
        from ..inference.runtime import pipeline_inference_metadata
        metadata = {"inference": pipeline_inference_metadata(self.pipeline), **common, "configuration": self.configuration.configuration,
                    "ablation_configurations": json.loads(self._suite_json),
                    "primary_metric": f"NDCG@{k}", "std_ddof": 0, "average_precision_cutoff": None,
                    "selection_allowed": phase == Split.DEVELOPMENT,
                    "sample_ids": sorted(s.sample_id for s in partition.samples),
                    "timestamp": datetime.now(timezone.utc).isoformat(), "git_commit_hash": _git_commit()}
        report = AblationReport(metadata, tuple(rows), tuple(summary))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(self.output_dir / f"{phase.value}.csv", summary, SUMMARY_FIELDS)
        _write_csv(self.output_dir / f"{phase.value}.per_sample.csv", rows, PER_SAMPLE_FIELDS)
        from .checkpoints import atomic_json
        atomic_json(self.output_dir / f"{phase.value}.metadata.json", metadata)
        self.configuration.save(self.output_dir / "frozen_configuration.json")
        return report
