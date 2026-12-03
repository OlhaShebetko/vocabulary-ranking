"""Synthetic experiments: mocked ML, real pipeline/rankers/metrics and CSV output."""
import csv
from dataclasses import replace
import json
from unittest.mock import Mock

from PIL import Image
import pytest

from test_pipeline_integration import pipeline  # reusable fixture with mocked heavy inference
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.datasets import (DatasetMetadata, DatasetPartition, ExperimentDataset,
    ExperimentSample, DataLeakageError, prepare_experiment_data)
from vocabulary_ranking.evaluation.experiments import (ExperimentRunner, FrozenExperimentConfiguration,
    FrozenConfigurationError)
from vocabulary_ranking.ranking.normalization import ScoreNormalizer, NormalizerNotFittedError


@pytest.fixture
def data(tmp_path):
    def make(name, role, count):
        samples = []
        for i in range(count):
            path = tmp_path / f"{name}{i}.png"
            Image.new("RGB", (4, 3), "red").save(path)
            samples.append(ExperimentSample(f"{name}{i}", path, "A1", ("cup", "red"),
                                            {"cup": 3, "red": 1}, scene="kitchen"))
        return ExperimentDataset(DatasetMetadata(name, "1", role, "synthetic tests", count), tuple(samples))
    return prepare_experiment_data(make("A", "development_source", 10),
                                   make("B", "external_test", 3), tmp_path / "split.json")


def freeze(pipeline, data):
    return FrozenExperimentConfiguration.from_development(pipeline, data.dataset_a.development, k=1)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_same_frozen_configuration_both_modes(pipeline, data, tmp_path):
    config = freeze(pipeline, data)
    original = config.configuration
    # No normalization fitting is permitted during inference.
    pipeline.normalizer.fit = Mock(side_effect=AssertionError("test-data fitting"))
    runner = ExperimentRunner(pipeline, config, output_dir=tmp_path / "results")
    internal, external = runner.run_both(data.dataset_a.internal_test, data.cross_domain_test)
    assert len(internal.per_sample) == 2 * 5
    assert len(external.per_sample) == 3 * 5
    # Heavy stages run once per sample, not once per strategy.
    assert pipeline.detector.detect.call_count == 5
    assert pipeline.context_analyzer.backend.generate.call_count == 5
    pipeline.normalizer.fit.assert_not_called()
    assert internal.metadata["configuration_hash"] == external.metadata["configuration_hash"] == config.configuration_hash
    assert internal.metadata["configuration"] == external.metadata["configuration"] == original
    assert internal.metadata["normalization"] == external.metadata["normalization"]
    assert set(internal.metadata["model_identifiers"]) == {"detector", "caption", "semantic"}
    assert internal.metadata["timestamp"]
    for mode, count in (("internal_test", 2), ("cross_domain_test", 3)):
        directory = tmp_path / "results" / mode
        assert len(read_csv(directory / "per_sample.csv")) == count * 5
        assert len(read_csv(directory / "summary.csv")) == 5
        assert json.loads((directory / "metadata.json").read_text())["split"] == mode
    comparison = read_csv(tmp_path / "results" / "experiment_comparison.csv")
    assert len(comparison) == 10
    assert {row["evaluation_scenario"] for row in comparison} == {"internal_test", "cross_domain_test"}
    assert FrozenExperimentConfiguration.load(tmp_path / "results" / "frozen_configuration.json") == config
    # Access returns a copy rather than mutable configuration shared across scenarios.
    config.configuration["pipeline"]["weights"]["visual"] = 0
    assert config.configuration == original


def test_manual_metrics_full_ap_and_population_std(pipeline, data, tmp_path):
    report = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path / "results").run_internal_test(data.dataset_a.internal_test)
    row = next(row for row in report.per_sample if row["ranking_method"] == "visual")
    # cup is first, red second: P@1=1, R@1=1/2, NDCG@1=1; full AP=1.
    assert row["precision"] == row["ndcg"] == row["average_precision"] == 1
    assert row["recall"] == .5
    assert row["candidate_count"] == 2
    summary = next(row for row in report.summary if row["ranking_method"] == "visual")
    assert summary["map"] == 1
    assert summary["std_ndcg"] == 0
    assert summary["n_samples"] == 2
    assert {row["ranking_method"] for row in report.summary} == {"proposed", "visual", "semantic", "cefr", "educational"}


@pytest.mark.parametrize("change", ["weights", "threshold", "normalization", "semantic"])
def test_configuration_drift_rejected_before_inference(pipeline, data, tmp_path, change):
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path)
    if change == "weights":
        pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
    elif change == "threshold":
        pipeline.detector.config = replace(pipeline.detector.config, confidence_threshold=.8)
    elif change == "normalization":
        pipeline.normalizer = ScoreNormalizer(constant_score=.5)
    else:
        pipeline.scorer.semantic.config = replace(pipeline.scorer.semantic.config, prompt_template="{word}")
    with pytest.raises(FrozenConfigurationError):
        runner.run_internal_test(data.dataset_a.internal_test)
    pipeline.detector.detect.assert_not_called()


def test_mutation_during_inference_rejected(pipeline, data, tmp_path):
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path / "results")
    def detect(image):
        pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
        return []
    pipeline.detector.detect.side_effect = detect
    with pytest.raises(FrozenConfigurationError):
        runner.run_internal_test(data.dataset_a.internal_test)
    assert not (tmp_path / "results" / "internal_test" / "per_sample.csv").exists()


def test_wrong_splits_and_development_overlap_rejected(pipeline, data, tmp_path):
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path)
    with pytest.raises(DataLeakageError):
        runner.run_internal_test(data.dataset_a.development)
    with pytest.raises(DataLeakageError):
        runner.run_cross_domain_test(data.dataset_a.internal_test)
    overlap = DatasetPartition(data.dataset_a.development.dataset, "internal_test", data.dataset_a.development.samples)
    with pytest.raises(DataLeakageError):
        runner.run_internal_test(overlap)
    with pytest.raises(DataLeakageError):
        FrozenExperimentConfiguration.from_development(pipeline, data.cross_domain_test)
    pipeline.detector.detect.assert_not_called()


def test_external_overlap_with_any_a_sample_rejected(pipeline, data, tmp_path):
    a = data.dataset_a.development.dataset
    samples = (replace(data.cross_domain_test.samples[0], sample_id=a.samples[0].sample_id),)
    b = ExperimentDataset(replace(data.cross_domain_test.dataset.metadata, number_of_samples=1), samples)
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path)
    with pytest.raises(DataLeakageError):
        runner.run_cross_domain_test(DatasetPartition(b, "cross_domain_test", samples))


def test_unfitted_minmax_cannot_be_frozen(pipeline, data):
    pipeline.normalizer = ScoreNormalizer("min-max")
    with pytest.raises(NormalizerNotFittedError):
        freeze(pipeline, data)


def test_existing_other_configuration_rejected(pipeline, data, tmp_path):
    ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path).run_internal_test(data.dataset_a.internal_test)
    pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path)
    with pytest.raises(FrozenConfigurationError):
        runner.run_cross_domain_test(data.cross_domain_test)


def test_empty_split_and_no_relevant_words(pipeline, data, tmp_path):
    runner = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path)
    empty = DatasetPartition(data.dataset_a.internal_test.dataset, "internal_test", ())
    report = runner.run_internal_test(empty)
    assert not report.per_sample
    assert all(row["n_samples"] == 0 and row["map"] is None for row in report.summary)
    external = data.cross_domain_test
    samples = tuple(replace(sample, expert_ranking=(), relevance={}) for sample in external.samples)
    dataset = ExperimentDataset(external.dataset.metadata, samples)
    report = runner.run_cross_domain_test(DatasetPartition(dataset, "cross_domain_test", samples))
    assert all(row[metric] == 0 for row in report.per_sample for metric in ("precision", "recall", "ndcg", "average_precision"))


def test_nonzero_population_std_and_map(pipeline, data, tmp_path):
    samples = tuple(replace(s, expert_ranking=(word,), relevance={word: 1})
                    for s, word in zip(data.cross_domain_test.samples, ("cup", "red")))
    dataset = ExperimentDataset(replace(data.cross_domain_test.dataset.metadata, number_of_samples=2), samples)
    report = ExperimentRunner(pipeline, freeze(pipeline, data), output_dir=tmp_path).run_cross_domain_test(
        DatasetPartition(dataset, "cross_domain_test", samples))
    visual = next(row for row in report.summary if row["ranking_method"] == "visual")
    assert visual["precision"] == visual["recall"] == visual["ndcg"] == .5
    assert visual["std_precision"] == visual["std_recall"] == visual["std_ndcg"] == .5
    assert visual["map"] == .75
    assert visual["std_ap"] == .25


def test_development_fitted_minmax_reused_without_refit(pipeline, data, tmp_path):
    from vocabulary_ranking.datasets import fit_normalizer_on_development
    development = data.dataset_a.development
    matrices = {s.sample_id: pipeline.rank_vocabulary(s.image, s.target_level.value, 1).criterion_matrix
                for s in development.samples}
    normalizer = ScoreNormalizer("min-max", constant_score=.4)
    fit_normalizer_on_development(normalizer, development, matrices)
    pipeline.normalizer = normalizer
    config = freeze(pipeline, data)
    normalizer.fit = Mock(side_effect=AssertionError("refit"))
    a, b = ExperimentRunner(pipeline, config, output_dir=tmp_path).run_both(
        data.dataset_a.internal_test, data.cross_domain_test)
    assert a.metadata["normalization"] == b.metadata["normalization"]
    assert a.metadata["normalization"]["strategy"] == "min-max"
    assert len(a.metadata["normalization"]["ranges"]) == 5
    normalizer.fit.assert_not_called()
