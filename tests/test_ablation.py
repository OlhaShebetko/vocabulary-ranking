"""Synthetic ablation studies with mocked heavy ML components."""
import csv
from dataclasses import replace
import json
from unittest.mock import Mock

import pytest
from test_pipeline_integration import pipeline
from test_experiments import data
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.datasets import DatasetPartition, DataLeakageError
from vocabulary_ranking.evaluation import (AblationStudyRunner, FrozenExperimentConfiguration,
                                         FrozenConfigurationError, build_ablation_configurations)
from vocabulary_ranking.ranking.ranker import WeightedSumRanker


def test_renormalization():
    original = RankingWeights()
    variants = build_ablation_configurations(original)
    assert [v.name for v in variants] == ["M1", "M2", "M3", "M4", "Proposed"]
    for index, variant in enumerate(variants, 1):
        assert len(variant.active_criteria) == index
        weights = variant.weights.as_dict()
        assert sum(weights.values()) == pytest.approx(1)
        for criterion, value in weights.items():
            if criterion not in variant.active_criteria:
                assert value == 0
            else:
                total = sum(original.as_dict()[c] for c in variant.active_criteria)
                assert value == pytest.approx(original.as_dict()[criterion] / total)
    assert variants[0].weights == RankingWeights(1, 0, 0, 0, 0)
    assert variants[1].weights == RankingWeights(.5, .5, 0, 0, 0)
    assert variants[-1].weights is original


def test_zero_active_mass_rejected():
    with pytest.raises(ValueError, match="M1"):
        build_ablation_configurations(RankingWeights(0, 1, 0, 0, 0))


def test_development_then_frozen_tests(pipeline, data, tmp_path):
    original = pipeline.weights
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    pipeline.normalizer.fit = Mock(side_effect=AssertionError("unexpected fit"))
    development = runner.run_development(data.dataset_a.development)
    internal = runner.run_internal_test(data.dataset_a.internal_test)
    cross = runner.run_cross_domain_test(data.cross_domain_test)
    assert pipeline.weights is original
    assert pipeline.detector.detect.call_count == 13  # one per sample, not five
    pipeline.normalizer.fit.assert_not_called()
    assert len(development.per_sample) == 8 * 5
    assert len(internal.per_sample) == 2 * 5
    assert len(cross.per_sample) == 3 * 5
    assert development.metadata["selection_allowed"]
    assert not internal.metadata["selection_allowed"]
    assert not cross.metadata["selection_allowed"]
    hashes = {r.metadata["configuration_hash"] for r in (development, internal, cross)}
    assert len(hashes) == 1
    assert development.metadata["ablation_configurations"] == internal.metadata["ablation_configurations"] == cross.metadata["ablation_configurations"]
    for report in (development, internal, cross):
        phase = report.metadata["phase"]
        assert all(row["phase"] == row["split"] == phase for row in (*report.summary, *report.per_sample))
        assert all(row["K"] == 5 for row in report.summary)
        with (tmp_path / f"{phase}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 5
        assert all(json.loads(row["weights"]) for row in rows)
        assert len(json.loads((tmp_path / f"{phase}.metadata.json").read_text())["ablation_configurations"]) == 5
    # Retuning/model selection cannot be resumed after looking at test results.
    with pytest.raises(DataLeakageError, match="closed"):
        runner.run_development(data.dataset_a.development)
    restarted = AblationStudyRunner(pipeline, runner.configuration, output_dir=tmp_path)
    with pytest.raises(DataLeakageError, match="closed"):
        restarted.run_development(data.dataset_a.development)


def test_hand_computed_metrics_at_five(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    report = runner.run_development(data.dataset_a.development)
    m1 = report.summary[0]
    # cup, red form a complete relevant ranking, despite K exceeding length.
    assert m1["precision"] == pytest.approx(2/5)
    assert m1["recall"] == m1["ndcg"] == m1["map"] == 1
    assert m1["std_ndcg"] == 0
    assert m1["n_samples"] == 8


def test_proposed_matches_original_ranker_and_shared_matrix(pipeline, data, tmp_path, monkeypatch):
    sample = data.dataset_a.development.samples[0]
    reference = pipeline.rank_vocabulary(sample.image, "A1", 5)
    expected = WeightedSumRanker(pipeline.weights).rank_matrix(reference.criterion_matrix)
    pipeline.rank_vocabulary = Mock(return_value=reference)
    original_rank = WeightedSumRanker.rank_matrix
    seen = []
    def rank(self, matrix):
        seen.append((self.weights, matrix))
        result = original_rank(self, matrix)
        if self.weights == pipeline.weights:
            assert result == expected
        return result
    monkeypatch.setattr(WeightedSumRanker, "rank_matrix", rank)
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    subset = DatasetPartition(data.dataset_a.development.dataset, "development", (sample,))
    runner.run_development(subset)
    assert pipeline.rank_vocabulary.call_count == 1
    assert len(seen) == 5
    assert all(matrix is reference.criterion_matrix for _, matrix in seen)


def test_wrong_phase_and_disguised_test_samples_rejected(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    with pytest.raises(DataLeakageError):
        runner.run_development(data.dataset_a.internal_test)
    with pytest.raises(DataLeakageError):
        runner.run_internal_test(data.cross_domain_test)
    disguised = DatasetPartition(data.dataset_a.internal_test.dataset, "development", data.dataset_a.internal_test.samples)
    with pytest.raises(DataLeakageError):
        runner.run_development(disguised)
    disguised = DatasetPartition(data.dataset_a.development.dataset, "internal_test", data.dataset_a.development.samples)
    with pytest.raises(DataLeakageError):
        runner.run_internal_test(disguised)
    with pytest.raises(DataLeakageError):
        AblationStudyRunner.for_development(pipeline, data.cross_domain_test, output_dir=tmp_path)
    pipeline.detector.detect.assert_not_called()


def test_parameter_drift_rejected(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    pipeline.detector.config = replace(pipeline.detector.config, confidence_threshold=.8)
    with pytest.raises(FrozenConfigurationError):
        runner.run_internal_test(data.dataset_a.internal_test)
    pipeline.detector.detect.assert_not_called()


def test_changed_suite_rejected(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    runner.variants = runner.variants[:1]
    with pytest.raises(FrozenConfigurationError, match="suite"):
        runner.run_cross_domain_test(data.cross_domain_test)
    pipeline.detector.detect.assert_not_called()


def test_existing_study_cannot_change_configuration(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    runner.run_development(data.dataset_a.development)
    pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
    changed = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    with pytest.raises(FrozenConfigurationError):
        changed.run_development(data.dataset_a.development)


def test_empty_development_has_missing_aggregates(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    report = runner.run_development(DatasetPartition(data.dataset_a.development.dataset, "development", ()))
    assert report.per_sample == ()
    assert all(row["map"] is None and row["n_samples"] == 0 for row in report.summary)


def test_saved_configuration_can_run_external_without_development_inference(pipeline, data, tmp_path):
    frozen = FrozenExperimentConfiguration.from_development(pipeline, data.dataset_a.development, k=5)
    frozen.save(tmp_path / "config.json")
    runner = AblationStudyRunner(pipeline, FrozenExperimentConfiguration.load(tmp_path / "config.json"), output_dir=tmp_path / "ablation")
    report = runner.run_cross_domain_test(data.cross_domain_test)
    assert report.metadata["primary_metric"] == "NDCG@5"
    assert pipeline.detector.detect.call_count == 3


def test_cross_domain_overlap_rejected(pipeline, data, tmp_path):
    from vocabulary_ranking.datasets import ExperimentDataset
    a = data.dataset_a.development.dataset
    sample = replace(data.cross_domain_test.samples[0], sample_id=a.samples[0].sample_id)
    b = ExperimentDataset(replace(data.cross_domain_test.dataset.metadata, number_of_samples=1), (sample,))
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    with pytest.raises(DataLeakageError):
        runner.run_cross_domain_test(DatasetPartition(b, "cross_domain_test", (sample,)))
    pipeline.detector.detect.assert_not_called()


def test_parameter_mutation_during_inference_does_not_save_results(pipeline, data, tmp_path):
    runner = AblationStudyRunner.for_development(pipeline, data.dataset_a.development, output_dir=tmp_path)
    def detect(image):
        pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
        return []
    pipeline.detector.detect.side_effect = detect
    with pytest.raises(FrozenConfigurationError):
        runner.run_internal_test(data.dataset_a.internal_test)
    assert not (tmp_path / "internal_test.csv").exists()
