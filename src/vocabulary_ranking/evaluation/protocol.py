"""One-way orchestration of development selection and two frozen evaluations."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
import platform

from ..datasets import (load_dataset, prepare_experiment_data, ExperimentConfig, HyperparameterTuner,
                        WeightOptimizer, WeightSearchConfig, DataLeakageError)
from ..datasets.splitting import dataset_fingerprint
from .experiments import (ExperimentRunner, FrozenExperimentConfiguration, _canonical,
                         _write_csv, SUMMARY_FIELDS, _git_commit, environment_metadata)
from .ablation import AblationStudyRunner, SUMMARY_FIELDS as ABLATION_FIELDS


@dataclass(frozen=True)
class ProtocolConfig:
    dataset_a: Path
    dataset_b: Path
    split_manifest: Path
    output_dir: Path
    candidates: tuple[ExperimentConfig, ...]
    weight_search: WeightSearchConfig = WeightSearchConfig()
    development_fraction: float = .8
    random_seed: int = 42
    stratify: bool = True
    target_levels: tuple[str, ...] = ("A2", "B1", "B2")

    def __post_init__(self):
        for name in ("dataset_a", "dataset_b", "split_manifest", "output_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)).resolve())
        object.__setattr__(self, "candidates", tuple(self.candidates))
        from ..models import CEFRLevel
        levels = tuple(CEFRLevel(level).value for level in self.target_levels)
        if not levels or len(set(levels)) != len(levels):
            raise ValueError("target_levels must contain unique valid CEFR levels")
        object.__setattr__(self, "target_levels", levels)
        if not self.candidates or any(not isinstance(c, ExperimentConfig) or c.k != 5 for c in self.candidates):
            raise ValueError("Protocol requires ExperimentConfig candidates with K=5")
        if not isinstance(self.weight_search, WeightSearchConfig) or self.weight_search.k != 5:
            raise ValueError("Protocol weight search must use K=5")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be integer")
        if not isinstance(self.stratify, bool):
            raise ValueError("stratify must be boolean")
        if isinstance(self.development_fraction, bool) or not 0 < self.development_fraction < 1:
            raise ValueError("development_fraction must be in (0,1)")


def _merge(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def load_protocol_config(path):
    """Strict local JSON config; relative paths are resolved against its directory."""
    path = Path(path).resolve()
    from ..datasets.loading import read_json
    data = read_json(path)
    allowed = {"dataset_a", "dataset_b", "split_manifest", "output_dir", "experiment",
               "parameter_candidates", "weight_search", "random_seed", "development_fraction", "stratify", "target_levels"}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError("Invalid protocol configuration fields")
    def resolve(value):
        candidate = Path(value)
        return (path.parent / candidate).resolve()
    values = dict(data["experiment"])
    for name in ("cefr_lexicon", "lexical_statistics"):
        values[name] = resolve(values[name])
    for name in ("detector", "context", "semantic"):
        values[name] = dict(values.get(name, {}))
        model = values[name].get("model")
        if isinstance(model, str) and model.startswith(("./", "../")):
            values[name]["model"] = str(resolve(model))
    seed = data.get("random_seed", 42)
    values.setdefault("random_seed", seed)
    base = ExperimentConfig.from_dict(values)
    variants = data.get("parameter_candidates", [])
    if not isinstance(variants, list) or any(not isinstance(v, dict) for v in variants):
        raise ValueError("parameter_candidates must be a list of parameter overrides")
    candidates = (base, *(ExperimentConfig.from_dict(_merge(base.to_dict(), v)) for v in variants))
    search = dict(data.get("weight_search", {}))
    search.setdefault("random_seed", seed)
    return ProtocolConfig(resolve(data["dataset_a"]), resolve(data["dataset_b"]),
                          resolve(data.get("split_manifest", "../data/splits/dataset_a_split.json")),
                          resolve(data.get("output_dir", "../results")), candidates, WeightSearchConfig(**search),
                          data.get("development_fraction", .8), seed, data.get("stratify", True),
                          tuple(data.get("target_levels", ("A2", "B1", "B2"))))


def _metric_table(rows):
    lines = ["| Method | K | Precision | Recall | F1 | NDCG | MAP | Samples |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        def display(name):
            value = row[name]
            return "n/a" if value is None else f"{value:.6f}"
        lines.append(f"| {row['ranking_method']} | {row['K']} | {display('precision')} | {display('recall')} | {display('f1')} | {display('ndcg')} | {display('map')} | {row['n_samples']} |")
    return "\n".join(lines)


class FullExperimentProtocol:
    """Tune only development, freeze once, then evaluate without tuning callbacks.

    Parameter/threshold candidates are explicit. Weight search follows parameter
    selection; this is a sequential development procedure, not joint optimization.
    K=5 matches the specified primary development objective. Dependencies can be
    injected for offline tests. Existing frozen study directories cannot retune.
    """
    def __init__(self, config: ProtocolConfig, *, pipeline_factory=None):
        self.config = config
        self.pipeline_factory = pipeline_factory

    def run(self, *, resume=False):
        config = self.config
        output = config.output_dir
        if not resume and ((output / "final_config.json").exists() or (output / "tuning/final_frozen_config.json").exists()):
            raise DataLeakageError("This run is already frozen; use a new output_dir for a new development study")
        from .checkpoints import InferenceCheckpoints, atomic_json, file_hash
        from .experiments import _plain
        from ..datasets.image_audit import audit_datasets
        preflight = audit_datasets((config.dataset_a, config.dataset_b))
        if not preflight["passed"]:
            atomic_json(output / "strict_image_preflight.json", preflight)
            raise ValueError(f"Strict image preflight failed; see {output / 'strict_image_preflight.json'}")
        data = prepare_experiment_data(load_dataset(config.dataset_a), load_dataset(config.dataset_b),
                                       config.split_manifest, seed=config.random_seed,
                                       development_fraction=config.development_fraction, stratify=config.stratify)
        development = data.dataset_a.development
        internal = data.dataset_a.internal_test
        if {s.sample_id for s in development.samples} & {s.sample_id for s in internal.samples}:
            raise DataLeakageError("Development/internal overlap")
        atomic_json(output / "strict_image_preflight.json", preflight)
        source_root = Path(__file__).resolve().parents[1]
        binding = {"schema_version": 1, "protocol": _plain(config),
                   "dataset_a": dataset_fingerprint(development.dataset),
                   "dataset_b": dataset_fingerprint(data.cross_domain_test.dataset),
                   "dataset_files": {str(path): file_hash(path) for path in (config.dataset_a, config.dataset_b)},
                   "image_sha256": {str(sample.image): sample.image_sha256 or file_hash(sample.image)
                                    for dataset in (development.dataset, data.cross_domain_test.dataset)
                                    for sample in dataset.samples},
                   "split_manifest_sha256": file_hash(config.split_manifest),
                   "resources": {str(path): file_hash(path) for candidate in config.candidates
                                 for path in (candidate.cefr_lexicon, candidate.lexical_statistics)},
                   "environment": environment_metadata(),
                   "implementation": {str(path.relative_to(source_root)): file_hash(path)
                                      for path in sorted(source_root.rglob("*.py"))}}
        checkpoints = InferenceCheckpoints(output / "checkpoints", binding, resume=resume)
        import logging
        log = logging.getLogger(__name__)
        inventory = checkpoints.inventory()
        log.info("Resume=%s completed matrices=%d unique images=%d; unfinished samples require inference",
                 resume, inventory["completed_matrices"], inventory["completed_unique_images"])
        def checkpoint_factory(candidate):
            pipeline = self.pipeline_factory(candidate) if self.pipeline_factory else candidate.build_pipeline()
            return checkpoints.attach(pipeline)
        frozen_path = output / "final_config.json"
        if not frozen_path.exists():
            frozen_path = output / "tuning/final_frozen_config.json"
        if resume and frozen_path.exists():
            frozen = FrozenExperimentConfiguration.load(frozen_path)
            origin = frozen.configuration["development_origin"]
            if (origin["dataset_fingerprint"] != binding["dataset_a"] or
                    set(origin["development_sample_ids"]) != {s.sample_id for s in development.samples} or
                    frozen.configuration["random_seed"] != config.random_seed):
                raise DataLeakageError("Frozen configuration development/dataset/seed does not match resume")
            for other in (output / "tuning/final_frozen_config.json", output / "frozen_configuration.json"):
                if other.exists() and FrozenExperimentConfiguration.load(other) != frozen:
                    raise DataLeakageError("Persisted frozen configurations disagree")
            candidate = ExperimentConfig.from_frozen(frozen)
            pipeline = checkpoint_factory(candidate)
            frozen.assert_matches(pipeline)
            from ..inference.runtime import pipeline_inference_metadata
            from .checkpoints import CheckpointMismatchError
            if frozen.configuration.get("inference") != pipeline_inference_metadata(pipeline):
                raise CheckpointMismatchError("Frozen model/dependency/device provenance differs from current runtime")
            study = AblationStudyRunner(pipeline, frozen, output_dir=output / "ablation")
            development_ablation = self._completed_ablation(development, frozen, "development")
            if development_ablation is None:
                raise DataLeakageError("Frozen resume lacks completed development ablation; cannot reopen selection after testing")
            log.info("Resuming frozen final evaluation; tuning and development selection remain closed")
        else:
            tuner = HyperparameterTuner(pipeline_factory=checkpoint_factory, output_dir=output / "tuning")
            selected = tuner.search(development, config.candidates)
            pipeline = tuner.selected_pipeline
            from ..datasets.image_audit import rank_sample
            matrices = {s.sample_id: rank_sample(pipeline, s, development.dataset.metadata.dataset_name, "development", 5).criterion_matrix
                        for s in development.samples}
            optimizer = WeightOptimizer(config=config.weight_search, initial_weights=selected.config.weights,
                                        output_dir=output / "tuning")
            if config.weight_search.cv_folds > 1 and selected.config.normalization_strategy == "min-max":
                from ..datasets import fit_normalizer_on_development
                def builder(training, validation):
                    normalizer = replace(selected.config, normalization_ranges=()).normalizer()
                    fit_normalizer_on_development(normalizer, training,
                                                  {s.sample_id: matrices[s.sample_id] for s in training.samples})
                    return {s.sample_id: normalizer.transform(matrices[s.sample_id]) for s in validation.samples}
                optimized = optimizer.fit(development, fold_matrix_builder=builder)
            else:
                optimized = optimizer.fit(development, matrices)
            final_candidate = replace(selected.config, weights=optimized.best_weights, normalization_ranges=())
            # Keep the complete search history: append final weight selection evaluation.
            history_path = output / "tuning/hyperparameter_search.csv"
            original_history = list(csv.DictReader(io.StringIO(history_path.read_text(encoding="utf-8"))))
            inference_history_path = output / "tuning/hyperparameter_search.metadata.json"
            original_inference_history = json.loads(inference_history_path.read_text())
            final_selection = tuner.search(development, [final_candidate])
            final_history = list(csv.DictReader(io.StringIO(history_path.read_text(encoding="utf-8"))))
            combined = []
            for stage, history in (("parameter_selection", original_history), ("final_weight_selection", final_history)):
                for row in history:
                    combined.append({**row, "trial": len(combined), "stage": stage})
            _write_csv(history_path, combined, (*original_history[0], "stage"))
            final_inference_history = json.loads(inference_history_path.read_text())
            combined_inference = []
            for stage, history in (("parameter_selection", original_inference_history), ("final_weight_selection", final_inference_history)):
                for record in history:
                    combined_inference.append({**record, "trial": len(combined_inference), "stage": stage})
            inference_history_path.write_text(json.dumps(combined_inference, indent=2, allow_nan=False) + "\n")
            pipeline = tuner.selected_pipeline
            # Snapshot the declared suite before development analysis; lifecycle freeze
            # happens only after all allowed development experiments have completed.
            snapshot = FrozenExperimentConfiguration.from_development(
                pipeline, development, k=5, random_seed=final_candidate.random_seed).configuration
            snapshot["experiment_config"] = final_selection.config.to_dict()
            study = AblationStudyRunner(pipeline, FrozenExperimentConfiguration(_canonical(snapshot)),
                                        output_dir=output / "ablation")
            development_ablation = study.run_development(development)
            frozen = tuner.freeze(development)
            frozen.save(output / "final_config.json")
            self._completed_ablation(development, frozen, "development")
        # No tuning operation occurs below this boundary.
        evaluator = ExperimentRunner(pipeline, frozen, output_dir=output)
        internal_report = self._completed_evaluation(internal, frozen, "internal_test") if resume else None
        if internal_report is None:
            internal_report = evaluator.run_internal_test(internal)
            self._completed_evaluation(internal, frozen, "internal_test")
        cross_report = self._completed_evaluation(data.cross_domain_test, frozen, "cross_domain_test") if resume else None
        if cross_report is None:
            cross_report = evaluator.run_cross_domain_test(data.cross_domain_test)
            self._completed_evaluation(data.cross_domain_test, frozen, "cross_domain_test")
        if study.configuration.configuration_hash != frozen.configuration_hash:
            raise DataLeakageError("Development ablation suite differs from frozen final configuration")
        internal_ablation = self._completed_ablation(internal, frozen, "internal_test") if resume else None
        if internal_ablation is None:
            internal_ablation = study.run_internal_test(internal)
            self._completed_ablation(internal, frozen, "internal_test")
        cross_ablation = self._completed_ablation(data.cross_domain_test, frozen, "cross_domain_test") if resume else None
        if cross_ablation is None:
            cross_ablation = study.run_cross_domain_test(data.cross_domain_test)
            self._completed_ablation(data.cross_domain_test, frozen, "cross_domain_test")
        final = output / "final"
        final.mkdir(parents=True, exist_ok=True)
        _write_csv(final / "internal_test.csv", internal_report.summary, SUMMARY_FIELDS)
        _write_csv(final / "cross_domain_test.csv", cross_report.summary, SUMMARY_FIELDS)
        all_rows = (*internal_report.summary, *cross_report.summary)
        _write_csv(final / "baselines.csv", [r for r in all_rows if r["ranking_method"] != "proposed"], SUMMARY_FIELDS)
        ablation_rows = (*development_ablation.summary, *internal_ablation.summary, *cross_ablation.summary)
        _write_csv(final / "ablation.csv", ablation_rows, ABLATION_FIELDS)
        frozen.save(final / "config.json")
        metadata = {"timestamp": datetime.now(timezone.utc).isoformat(), "git_commit_hash": _git_commit(),
                    "configuration_hash": frozen.configuration_hash, "python_version": platform.python_version(),
                    "dataset_a": internal_report.metadata["dataset"], "dataset_b": cross_report.metadata["dataset"],
                    "dataset_a_fingerprint": dataset_fingerprint(internal.dataset),
                    "dataset_b_fingerprint": dataset_fingerprint(data.cross_domain_test.dataset),
                    "split_manifest": str(config.split_manifest), "split_seed": config.random_seed,
                    "development_sample_ids": [s.sample_id for s in development.samples],
                    "internal_test": internal_report.metadata, "cross_domain_test": cross_report.metadata,
                    "selection_procedure": "development parameter candidates, then development weight search",
                    "primary_development_metric": "NDCG@5", "test_tuning_allowed": False,
                    "environment": environment_metadata(), "planned_target_levels": list(config.target_levels),
                    "observed_target_levels": sorted({s.target_level.value for s in
                        (*internal.dataset.samples, *data.cross_domain_test.dataset.samples)})}
        (final / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report = ("# Experimental protocol results\n\n"
                  f"Frozen configuration: `{frozen.configuration_hash}`.\n\n"
                  "Parameters were selected exclusively on Dataset A development. "
                  "The same frozen configuration was evaluated in both test scenarios.\n\n"
                  "## IN-DOMAIN PERFORMANCE\n\n" + _metric_table(internal_report.summary) +
                  "\n\n## CROSS-DOMAIN PERFORMANCE\n\n" + _metric_table(cross_report.summary) +
                  "\n\nMetrics are observed outputs of this run. AP uses the full ranking; "
                  "other metrics use K. No automatic superiority claim or statistical significance "
                  "claim is made. Ablation results by phase are in `ablation.csv`; "
                  "test ablation results were not used for selection.\n")
        (final / "report.md").write_text(report, encoding="utf-8")
        atomic_json(output / "checkpoints/progress.json", {**checkpoints.inventory(),
            "configuration_hash": frozen.configuration_hash, "reused_this_invocation": checkpoints.reused,
            "computed_this_invocation": checkpoints.computed, "protocol_completed": True})
        return frozen

    def _completed_evaluation(self, partition, frozen, phase):
        from .experiments import ExperimentReport, METHODS
        directory = self.config.output_dir / phase
        metadata_path = directory / "metadata.json"
        if not metadata_path.exists(): return None
        metadata = json.loads(metadata_path.read_text())
        if (metadata["configuration_hash"] != frozen.configuration_hash or metadata["configuration"] != frozen.configuration or metadata["split"] != phase or
                set(metadata["evaluated_sample_ids"]) != {s.sample_id for s in partition.samples} or
                metadata["dataset"] != _plain_metadata(partition.dataset.metadata)):
            raise DataLeakageError("Persisted evaluation differs from frozen dataset/split/configuration")
        rows = _read_completed_csv(directory / "per_sample.csv")
        summary = _read_completed_csv(directory / "summary.csv")
        expected = {(s.sample_id, method) for s in partition.samples for method in METHODS}
        if len(rows) != len(expected) or {(r["sample_id"], r["ranking_method"]) for r in rows} != expected:
            raise ValueError("Incomplete persisted evaluation; cannot mark partial samples complete")
        if len(summary) != len(METHODS) or {r["ranking_method"] for r in summary} != set(METHODS):
            raise ValueError("Incomplete persisted evaluation summary")
        required = ("metadata.json", "per_sample.csv", "summary.csv", "per_image.csv",
                    "paired_comparisons.csv", "reference_scope_summary.csv")
        if any(not (directory / name).is_file() for name in required):
            raise ValueError("Incomplete persisted evaluation artifacts")
        self._seal_stage(phase, [directory / name for name in required], frozen)
        import logging
        logging.getLogger(__name__).info("Reusing completed %s: %d samples / %d images; 0 evaluation samples remain",
            phase, len(partition.samples), len({s.image for s in partition.samples}))
        return ExperimentReport(metadata, tuple(rows), tuple(summary))

    def _completed_ablation(self, partition, frozen, phase):
        from .ablation import AblationReport
        directory = self.config.output_dir / "ablation"
        metadata_path = directory / (phase + ".metadata.json")
        if not metadata_path.exists(): return None
        metadata = json.loads(metadata_path.read_text())
        if (metadata["configuration_hash"] != frozen.configuration_hash or metadata["configuration"] != frozen.configuration or metadata["phase"] != phase or
                set(metadata["sample_ids"]) != {s.sample_id for s in partition.samples}):
            raise DataLeakageError("Persisted ablation differs from frozen phase/configuration")
        rows = _read_completed_csv(directory / (phase + ".per_sample.csv"))
        summary = _read_completed_csv(directory / (phase + ".csv"))
        variants = {v["name"] for v in metadata["ablation_configurations"]}
        expected = {(s.sample_id, variant) for s in partition.samples for variant in variants}
        if len(rows) != len(expected) or {(r["sample_id"], r["configuration"]) for r in rows} != expected:
            raise ValueError("Incomplete persisted ablation")
        self._seal_stage("ablation-" + phase, [metadata_path, directory / (phase + ".per_sample.csv"),
                                             directory / (phase + ".csv")], frozen)
        return AblationReport(metadata, tuple(rows), tuple(summary))

    def _seal_stage(self, stage, files, frozen):
        from .checkpoints import atomic_json, file_hash, CheckpointMismatchError
        marker = self.config.output_dir / "checkpoints/stages" / (stage + ".json")
        record = {"configuration_hash": frozen.configuration_hash,
                  "files": {str(path.relative_to(self.config.output_dir)): file_hash(path) for path in files}}
        if marker.exists() and json.loads(marker.read_text()) != record:
            raise CheckpointMismatchError("Persisted completed stage changed: " + stage)
        if not marker.exists(): atomic_json(marker, record)


def _plain_metadata(metadata):
    from .experiments import _plain
    return _plain(metadata)


def _read_completed_csv(path):
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8", newline="")))
    # Restore numeric values used by table generation and JSON outputs.
    for row in rows:
        for key in ("K", "n_samples", "n_images", "candidate_count"):
            if key in row: row[key] = int(row[key])
        for key in ("precision", "recall", "f1", "ndcg", "map", "average_precision",
                    "std_precision", "std_recall", "std_f1", "std_ndcg", "std_ap"):
            if key in row: row[key] = float(row[key]) if row[key] else None
    from math import isfinite
    for row in rows:
        for name in ("precision", "recall", "f1", "ndcg", "map", "average_precision"):
            value = row.get(name)
            if value is not None and (not isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Invalid persisted metric: " + name)
    return rows
