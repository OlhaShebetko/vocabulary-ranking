"""Evaluation of a development-frozen method on two independent test scenarios."""
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import platform
from importlib.metadata import version, PackageNotFoundError

from ..config import RankingConfig, RankingWeights
from ..datasets import (DatasetPartition, DataLeakageError, Split, require_development,
                        validate_independent_datasets)
from ..datasets.splitting import dataset_fingerprint
from ..datasets.schema import require_evaluation_judgments
from ..ranking.normalization import NormalizerNotFittedError
from ..ranking.strategies import METHODS, compare_rankings
from .metrics import precision_at_k, recall_at_k, ndcg_at_k, average_precision, f1_at_k


class FrozenConfigurationError(ValueError):
    """An evaluation attempted to change the development-frozen configuration."""


def _plain(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _component(component):
    config = getattr(component, "config", None)
    settings = _plain(config) if is_dataclass(config) and not isinstance(config, type) else {}
    result = {"implementation": f"{type(component).__module__}.{type(component).__qualname__}",
              "config": settings}
    provider = getattr(component, "provider", None)
    if provider is not None:
        path = getattr(provider, "path", None)
        result["provider"] = f"{type(provider).__module__}.{type(provider).__qualname__}"
        if isinstance(path, (str, Path)):
            path = Path(path)
            result["dataset_path"] = str(path.resolve())
            result["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Frequency normalization depends on the loaded corpus maximum.
    maximum = getattr(component, "max_frequency", None)
    if isinstance(maximum, (int, float)):
        result["max_frequency"] = maximum
    return result


def _pipeline_settings(pipeline):
    normalizer = pipeline.normalizer
    if normalizer.strategy == "min-max" and normalizer.fitted_ranges is None:
        raise NormalizerNotFittedError("Fit min-max on development data before freezing")
    settings = {
        "weights": pipeline.weights.as_dict(),
        "detector": _component(pipeline.detector),
        "caption": _component(getattr(pipeline.context_analyzer, "backend", pipeline.context_analyzer)),
        "context_analyzer": _component(pipeline.context_analyzer),
        "preprocessor": _component(pipeline.preprocessor),
        "generator": _component(pipeline.generator),
        "criteria": {name: _component(getattr(pipeline.scorer, name))
                     for name in ("visual", "semantic", "cefr", "educational", "contextual")},
        "normalization": {"strategy": normalizer.strategy,
                          "constant_score": normalizer.constant_score,
                          "out_of_range": "clip", "ranges": _plain(normalizer.fitted_ranges)},
        "ranking_methods": list(METHODS),
        "tie_breaking": {"proposed": "final descending, semantic descending, word ascending",
                         "baselines": "selected score descending, word ascending"},
    }
    settings["criteria"]["semantic"]["backend"] = _component(pipeline.scorer.semantic.backend)
    return settings


def environment_metadata():
    """Record exact installed versions without importing/loading optional models."""
    packages = {}
    for name in ("vocabulary-ranking", "Pillow", "simplemma", "numpy", "torch", "transformers", "ultralytics"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    from ..inference.runtime import runtime_versions
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "cuda_version": runtime_versions()["cuda_version"]}


@dataclass(frozen=True)
class FrozenExperimentConfiguration:
    """Immutable JSON snapshot with tuning origin, K and reproducibility metadata.

    Freezing records the declared development origin; it cannot prove how a human
    selected parameters. No tuning or normalization fitting occurs in this API.
    """
    canonical_json: str

    @property
    def configuration_hash(self):
        return hashlib.sha256(self.canonical_json.encode()).hexdigest()

    @property
    def configuration(self):
        """Return a copy, so callers cannot mutate the frozen artifact."""
        return json.loads(self.canonical_json)

    @classmethod
    def from_development(cls, pipeline, development: DatasetPartition, *, k=10, random_seed=42):
        require_development(development)
        RankingConfig("A1", k, pipeline.weights)
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError("random_seed must be an integer")
        from ..inference.runtime import pipeline_inference_metadata
        return cls(_canonical({
            "inference": pipeline_inference_metadata(pipeline),
            "pipeline": _pipeline_settings(pipeline), "K": k, "random_seed": random_seed,
            "development_origin": {
                "dataset": _plain(development.dataset.metadata),
                "dataset_fingerprint": dataset_fingerprint(development.dataset),
                "dataset_sample_ids": sorted(s.sample_id for s in development.dataset.samples),
                "dataset_image_sha256": sorted({s.image_sha256 for s in development.dataset.samples if s.image_sha256}),
                "development_sample_ids": sorted(s.sample_id for s in development.samples),
                "split": development.split.value,
            },
        }))

    def assert_matches(self, pipeline):
        from ..inference.runtime import pipeline_inference_metadata
        recorded = self.configuration.get("inference", {}).get("models", {})
        components = {"yolo": pipeline.detector, "blip": getattr(pipeline.context_analyzer, "backend", None),
                      "clip": getattr(getattr(pipeline.scorer, "semantic", None), "backend", None)}
        for name, model in recorded.items():
            component = components.get(name)
            if model.get("weights_sha256") and getattr(component, "inference_metadata", None) is None:
                loader = getattr(component, "load", None)
                if callable(loader):
                    loader()
        current = pipeline_inference_metadata(pipeline)["models"]
        for name, model in recorded.items():
            if model.get("weights_sha256") and model != current.get(name):
                raise FrozenConfigurationError(f"Loaded model/device differs from frozen inference provenance: {name}")
        if _canonical(_pipeline_settings(pipeline)) != _canonical(self.configuration["pipeline"]):
            raise FrozenConfigurationError("Pipeline differs from the development-frozen configuration")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from .checkpoints import atomic_json
        atomic_json(path, self.configuration)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"pipeline", "K", "random_seed", "development_origin"}
        if not required <= set(data) or set(data) - required - {"experiment_config", "inference"}:
            raise FrozenConfigurationError("Invalid frozen configuration artifact")
        RankingConfig("A1", data["K"], RankingWeights(**data["pipeline"]["weights"]))
        if data["development_origin"]["split"] != Split.DEVELOPMENT.value:
            raise DataLeakageError("Frozen configuration must originate from development")
        if "experiment_config" in data:
            from ..datasets.research import ExperimentConfig
            research = ExperimentConfig.from_dict(data["experiment_config"])
            if (research.weights.as_dict() != data["pipeline"]["weights"] or
                    research.k != data["K"] or research.random_seed != data["random_seed"]):
                raise FrozenConfigurationError("Research configuration disagrees with frozen snapshot")
            for name, recorded in (("detector", data["pipeline"]["detector"]),
                                   ("context", data["pipeline"]["caption"]),
                                   *((n, data["pipeline"]["criteria"][n]) for n in
                                     ("visual", "semantic", "cefr", "educational", "contextual"))):
                if _plain(getattr(research, name)) != recorded["config"]:
                    raise FrozenConfigurationError(f"{name} differs from frozen snapshot")
            normalizer = research.normalizer()
            expected = {"strategy": normalizer.strategy, "constant_score": normalizer.constant_score,
                        "out_of_range": "clip", "ranges": _plain(normalizer.fitted_ranges)}
            if expected != data["pipeline"]["normalization"]:
                raise FrozenConfigurationError("Normalization differs from frozen snapshot")
        return cls(_canonical(data))


@dataclass(frozen=True)
class ExperimentReport:
    metadata: dict
    per_sample: tuple[dict, ...]
    summary: tuple[dict, ...]


def _git_commit():
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                   text=True, timeout=5, check=False)
        return completed.stdout.strip() if completed.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


PER_SAMPLE_FIELDS = ("dataset", "dataset_version", "evaluation_scenario", "sample_id",
                     "target_level", "image_id", "reference_scope", "ranking_method", "K", "candidate_count",
                     "precision", "recall", "f1", "ndcg", "average_precision")
SUMMARY_FIELDS = ("dataset", "dataset_version", "evaluation_scenario", "ranking_method", "K",
                  "precision", "recall", "ndcg", "map", "std_precision", "std_recall",
                  "std_ndcg", "std_ap", "n_samples", "reference_scope", "f1", "std_f1", "n_images",
                  *(f"{metric}_ci95_{end}" for metric in ("precision","recall","f1","ndcg","map") for end in ("low","high")))


def _write_csv(path, rows, fieldnames):
    import os
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists(): Path(temporary).unlink()


class ExperimentRunner:
    """Evaluate only held-out splits using one frozen configuration.

    Each sample produces one criterion matrix; all five strategies rank its exact
    candidate set. P/R/NDCG use K, AP uses the full ranking. Summary MAP=mean(AP).
    Standard deviations are population std (ddof=0). An empty split has count 0
    and missing aggregates (JSON null / empty CSV cells), never fabricated scores.
    This class never calls fit, fit_transform, an optimizer, or a tuning API.
    """

    def __init__(self, pipeline, configuration: FrozenExperimentConfiguration, *, output_dir="results", bootstrap_resamples=1000):
        if isinstance(bootstrap_resamples,bool) or not isinstance(bootstrap_resamples,int) or bootstrap_resamples<2:
            raise ValueError("bootstrap_resamples must be >=2")
        self.bootstrap_resamples = bootstrap_resamples
        self.pipeline = pipeline
        self.configuration = configuration
        self.output_dir = Path(output_dir)
        configuration.assert_matches(pipeline)

    def run_internal_test(self, partition):
        return self.run(partition, mode=Split.INTERNAL_TEST)

    def run_cross_domain_test(self, partition):
        return self.run(partition, mode=Split.CROSS_DOMAIN_TEST)

    def run(self, partition: DatasetPartition, *, mode):
        mode = Split(mode)
        if mode not in (Split.INTERNAL_TEST, Split.CROSS_DOMAIN_TEST) or partition.split != mode:
            raise DataLeakageError("ExperimentRunner accepts only the matching held-out test split")
        require_evaluation_judgments(partition)
        config = self.configuration.configuration
        origin = config["development_origin"]
        ids = {s.sample_id for s in partition.samples}
        if mode == Split.INTERNAL_TEST:
            if dataset_fingerprint(partition.dataset) != origin["dataset_fingerprint"]:
                raise DataLeakageError("Internal test must belong to the frozen configuration's Dataset A")
            if ids & set(origin["development_sample_ids"]):
                raise DataLeakageError("Internal test overlaps development samples")
        elif {s.sample_id for s in partition.dataset.samples} & set(origin["dataset_sample_ids"]):
            raise DataLeakageError("Cross-domain Dataset B overlaps Dataset A")
        if mode == Split.CROSS_DOMAIN_TEST and origin.get("dataset_image_sha256"):
            external_hashes = {hashlib.sha256(path.read_bytes()).hexdigest() for path in {s.image for s in partition.dataset.samples}}
            if external_hashes & set(origin["dataset_image_sha256"]):
                raise DataLeakageError("Cross-domain images overlap frozen Dataset A SHA-256")
        self.configuration.assert_matches(self.pipeline)
        self._check_existing()
        checkpoint = getattr(self.pipeline, "_inference_checkpoints", None)
        if checkpoint is not None: checkpoint.report_partition(self.pipeline, partition, mode.value)
        rows = []
        weights = RankingWeights(**config["pipeline"]["weights"])
        for sample in partition.samples:
            self.configuration.assert_matches(self.pipeline)
            from ..datasets.image_audit import rank_sample
            result = rank_sample(self.pipeline, sample, partition.dataset.metadata.dataset_name, mode.value, config["K"])
            self.configuration.assert_matches(self.pipeline)
            # rank_vocabulary TOP-K does not truncate its full criterion matrix.
            for method, ranking in compare_rankings(result.criterion_matrix, weights).items():
                words = [word.word for word in ranking]
                rows.append({"dataset": partition.dataset.metadata.dataset_name,
                             "dataset_version": partition.dataset.metadata.dataset_version,
                             "evaluation_scenario": mode.value, "sample_id": sample.sample_id,
                             "target_level": sample.target_level.value, "image_id":sample.group_id or str(sample.image),
                             "reference_scope":(sample.ground_truth or {}).get("type","legacy_reference"), "ranking_method": method,
                             "K": config["K"], "candidate_count": len(words),
                             "precision": precision_at_k(words, sample.reference_relevance, config["K"]),
                             "recall": recall_at_k(words, sample.reference_relevance, config["K"]),
                             "f1": f1_at_k(words, sample.reference_relevance, config["K"]),
                             "ndcg": ndcg_at_k(words, sample.reference_relevance, config["K"]),
                             "average_precision": average_precision(words, sample.reference_relevance)})
        from .uncertainty import clustered_intervals
        intervals, per_image, paired = clustered_intervals(rows, seed=config["random_seed"], resamples=self.bootstrap_resamples)
        summaries = []
        for method in METHODS:
            subset = [row for row in rows if row["ranking_method"] == method]
            summary = {"dataset": partition.dataset.metadata.dataset_name,
                       "dataset_version": partition.dataset.metadata.dataset_version,
                       "evaluation_scenario": mode.value, "ranking_method": method,
                       "K": config["K"], "n_samples": len(subset),
                       "reference_scope":";".join(sorted({r["reference_scope"] for r in subset}))}
            for metric, label, std_label in (("precision", "precision", "std_precision"),
                                           ("recall", "recall", "std_recall"),
                                           ("f1", "f1", "std_f1"),
                                           ("ndcg", "ndcg", "std_ndcg"),
                                           ("average_precision", "map", "std_ap")):
                values = [row[metric] for row in subset]
                summary[label] = mean(values) if values else None
                summary[std_label] = pstdev(values) if values else None
            summary["n_images"]=len({r["image_id"] for r in subset})
            for metric,label in (("precision","precision"),("recall","recall"),("f1","f1"),("ndcg","ndcg"),("average_precision","map")):
                low,high=intervals.get(method,{}).get(metric,(None,None))
                summary[f"{label}_ci95_low"],summary[f"{label}_ci95_high"]=low,high
            summaries.append(summary)
        settings = config["pipeline"]
        from ..inference.runtime import pipeline_inference_metadata
        metadata = {"inference": pipeline_inference_metadata(self.pipeline), "dataset": _plain(partition.dataset.metadata), "split": mode.value,
                    "evaluated_sample_ids": sorted(ids),
                    "configuration_hash": self.configuration.configuration_hash,
                    "configuration": config, "weights": settings["weights"],
                    "model_identifiers": {
                        name: component["config"].get("model") for name, component in (
                            ("detector", settings["detector"]), ("caption", settings["caption"]),
                            ("semantic", settings["criteria"]["semantic"]))},
                    "thresholds": {"detector_confidence": settings["detector"]["config"].get("confidence_threshold")},
                    "normalization": settings["normalization"], "hyperparameters": settings,
                    "random_seed": config["random_seed"], "K": config["K"],
                    "timestamp": datetime.now(timezone.utc).isoformat(), "git_commit_hash": _git_commit(),
                    "std_ddof": 0, "average_precision_cutoff": None,
                    "environment": environment_metadata(),
                    "reference_scopes":sorted({r["reference_scope"] for r in rows}),
                    "inference_statistics":{"resampling_unit":"physical image, all levels together", "resamples":self.bootstrap_resamples,
                        "confidence_interval":"percentile bootstrap 95%", "paired_test":"two-sided paired sign-flip; Bonferroni across reported baseline/metric comparisons",
                        "limitations":"Image independence/symmetric paired null required; no automatic superiority claims"}}
        report = ExperimentReport(metadata, tuple(rows), tuple(summaries))
        self._save(report)
        directory=self.output_dir/mode.value
        _write_csv(directory/"per_image.csv",per_image,("image_id","ranking_method","n_levels", "precision","recall","f1","ndcg","average_precision"))
        _write_csv(directory/"paired_comparisons.csv",paired,("baseline","metric","n_images","mean_paired_delta","ci95_low","ci95_high","two_sided_sign_flip_p","bonferroni_adjusted_p"))
        scoped_rows=[]
        for scope in sorted({r["reference_scope"] for r in rows}):
            for method in METHODS:
                selected=[r for r in rows if r["reference_scope"]==scope and r["ranking_method"]==method]
                if selected:
                    scoped_rows.append({"reference_scope":scope,"ranking_method":method,"n_samples":len(selected),
                        **{m:mean(r[m] for r in selected) for m in ("precision","recall","f1","ndcg","average_precision")}})
        _write_csv(directory/"reference_scope_summary.csv",scoped_rows,
            ("reference_scope","ranking_method","n_samples","precision","recall","f1","ndcg","average_precision"))
        return report

    def run_both(self, internal_test, cross_domain_test):
        validate_independent_datasets(internal_test.dataset, cross_domain_test.dataset)
        return self.run_internal_test(internal_test), self.run_cross_domain_test(cross_domain_test)

    def _check_existing(self):
        for mode in (Split.INTERNAL_TEST, Split.CROSS_DOMAIN_TEST):
            path = self.output_dir / mode.value / "metadata.json"
            if path.exists():
                metadata = json.loads(path.read_text(encoding="utf-8"))
                if metadata["configuration_hash"] != self.configuration.configuration_hash:
                    raise FrozenConfigurationError("Existing results use another configuration; choose a separate output_dir")

    def _save(self, report):
        directory = self.output_dir / report.metadata["split"]
        directory.mkdir(parents=True, exist_ok=True)
        _write_csv(directory / "per_sample.csv", report.per_sample, PER_SAMPLE_FIELDS)
        _write_csv(directory / "summary.csv", report.summary, SUMMARY_FIELDS)
        from .checkpoints import atomic_json
        atomic_json(directory / "metadata.json", report.metadata)
        self.configuration.save(self.output_dir / "frozen_configuration.json")
        comparison = []
        for mode in (Split.INTERNAL_TEST, Split.CROSS_DOMAIN_TEST):
            path = self.output_dir / mode.value / "summary.csv"
            if path.exists():
                with path.open(encoding="utf-8", newline="") as stream:
                    comparison.extend(csv.DictReader(stream))
        _write_csv(self.output_dir / "experiment_comparison.csv", comparison, SUMMARY_FIELDS)
