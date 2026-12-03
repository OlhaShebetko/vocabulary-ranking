"""Unified tuning lifecycle with synthetic images and mocked ML."""
from copy import deepcopy
from dataclasses import replace, FrozenInstanceError
import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_experiments import data
from test_pipeline_integration import pipeline
from vocabulary_ranking.datasets import ExperimentConfig, HyperparameterTuner, DataLeakageError
from vocabulary_ranking.evaluation import FrozenExperimentConfiguration, FrozenConfigurationError, ExperimentRunner
from vocabulary_ranking.config import RankingWeights


@pytest.fixture
def config():
    fixtures = Path(__file__).parent / "fixtures"
    return ExperimentConfig(fixtures / "cefr_lexicon.csv", fixtures / "lexical_statistics.csv")


@pytest.fixture
def factory(pipeline):
    def build(config):
        instance = config.build_pipeline()
        instance.detector = deepcopy(pipeline.detector)
        instance.context_analyzer.backend = deepcopy(pipeline.context_analyzer.backend)
        instance.scorer.semantic.backend = deepcopy(pipeline.scorer.semantic.backend)
        instance.detector.config = config.detector
        instance.context_analyzer.backend.config = config.context
        for name in ("visual", "semantic", "cefr", "educational", "contextual"):
            getattr(instance.scorer, name).config = getattr(config, name)
        instance.weights = config.weights
        instance.normalizer = config.normalizer()
        return instance
    return build


@pytest.mark.parametrize("strategy", ["identity", "min-max"])
def test_development_search_freeze_and_exact_roundtrip(config, factory, data, tmp_path, strategy):
    candidate = replace(config, normalization_strategy=strategy)
    tuner = HyperparameterTuner(pipeline_factory=factory, output_dir=tmp_path)
    selected = tuner.search(data.dataset_a.development, [candidate, replace(candidate, cefr=replace(candidate.cefr, decay_lambda=.5))])
    assert len(selected.trials) == 2
    assert 0 <= selected.development_score <= 1
    with (tmp_path / "hyperparameter_search.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(row["split"] == "development" and row["metric"] == "NDCG@5" for row in rows)
    frozen = tuner.freeze(data.dataset_a.development)
    loaded = FrozenExperimentConfiguration.load(tmp_path / "final_frozen_config.json")
    assert frozen == loaded
    assert loaded.configuration_hash == frozen.configuration_hash
    restored = ExperimentConfig.from_frozen(loaded)
    assert restored == selected.config
    restored.save(tmp_path / "config.json")
    assert ExperimentConfig.load(tmp_path / "config.json") == restored
    if strategy == "min-max":
        assert len(restored.normalization_ranges) == 5
        assert restored.normalizer().fitted_ranges == tuner.selected_pipeline.normalizer.fitted_ranges
    with pytest.raises(FrozenInstanceError):
        restored.cefr.decay_lambda = 2
    with pytest.raises(FrozenInstanceError):
        frozen.canonical_json = "{}"
    runner = ExperimentRunner(tuner.selected_pipeline, loaded, output_dir=tmp_path / "evaluation")
    a, b = runner.run_both(data.dataset_a.internal_test, data.cross_domain_test)
    assert a.metadata["configuration_hash"] == b.metadata["configuration_hash"]
    with pytest.raises(DataLeakageError, match="closed"):
        tuner.search(data.dataset_a.development, [config])


def test_test_data_rejected_before_factory_or_outputs(config, data, tmp_path):
    factory = Mock()
    tuner = HyperparameterTuner(pipeline_factory=factory, output_dir=tmp_path / "output")
    for test in (data.dataset_a.internal_test, data.cross_domain_test):
        with pytest.raises(DataLeakageError):
            tuner.search(test, [config])
        with pytest.raises(DataLeakageError):
            tuner.freeze(test)
    factory.assert_not_called()
    assert not (tmp_path / "output").exists()


def test_selected_parameters_cannot_change_before_or_after_freeze(config, factory, data, tmp_path):
    tuner = HyperparameterTuner(pipeline_factory=factory, output_dir=tmp_path)
    tuner.search(data.dataset_a.development, [config])
    frozen = tuner.freeze(data.dataset_a.development)
    tuner.selected_pipeline.weights = RankingWeights(1, 0, 0, 0, 0)
    with pytest.raises(FrozenConfigurationError):
        tuner.freeze(data.dataset_a.development)
    with pytest.raises(FrozenConfigurationError):
        ExperimentRunner(tuner.selected_pipeline, frozen, output_dir=tmp_path / "final")


def test_no_invented_parameters_and_primary_metric(config, factory, data, tmp_path):
    with pytest.raises(TypeError):
        ExperimentConfig.from_dict({**config.to_dict(), "candidate_filter_threshold": .5})
    with pytest.raises(ValueError, match="NDCG@5"):
        HyperparameterTuner(pipeline_factory=factory, output_dir=tmp_path).search(data.dataset_a.development, [replace(config, k=10)])


def test_real_pipeline_can_be_rebuilt_lazily(config):
    instance = ExperimentConfig.from_dict(config.to_dict()).build_pipeline()
    assert instance.weights == config.weights
    assert instance.detector.config == config.detector
    assert instance.scorer.cefr.config == config.cefr
    assert instance.normalizer.strategy == config.normalization_strategy
