"""Regression cases discovered by the engineering/methodology audit."""
from dataclasses import replace
import json
from unittest.mock import Mock

import pytest
from test_experiments import data
from test_research_config import config, factory
from test_pipeline_integration import pipeline
from vocabulary_ranking.config import RankingConfig
from vocabulary_ranking.datasets import (DataLeakageError, HyperparameterTuner, WeightOptimizer,
                                         ExperimentConfig)
from vocabulary_ranking.evaluation import FrozenExperimentConfiguration, FrozenConfigurationError
from vocabulary_ranking.evaluation.experiments import environment_metadata


@pytest.mark.parametrize("component", ["hyperparameter", "weights-fit", "weights-optimize"])
def test_restart_cannot_retune_frozen_directory(data, config, tmp_path, component):
    directory = tmp_path / "tuning"
    directory.mkdir()
    (directory / "final_frozen_config.json").write_text("{}")
    callback = Mock()
    if component == "hyperparameter":
        tuner = HyperparameterTuner(pipeline_factory=callback, output_dir=directory)
        operation = lambda: tuner.search(data.dataset_a.development, [config])
    else:
        optimizer = WeightOptimizer(callback, output_dir=directory)
        operation = lambda: (optimizer.fit(data.dataset_a.development) if component == "weights-fit"
                             else optimizer.optimize(data.dataset_a.development, {}))
    with pytest.raises(DataLeakageError, match="frozen"):
        operation()
    callback.assert_not_called()


@pytest.mark.parametrize("field", ["weights", "semantic", "normalization"])
def test_conflicting_frozen_research_payload_rejected(data, config, factory, tmp_path, field):
    tuner = HyperparameterTuner(pipeline_factory=factory, output_dir=tmp_path)
    tuner.search(data.dataset_a.development, [config])
    frozen = tuner.freeze(data.dataset_a.development)
    payload = frozen.configuration
    if field == "weights":
        payload["experiment_config"]["weights"] = dict(visual=1, semantic=0, cefr=0, educational=0, context=0)
    elif field == "semantic":
        payload["experiment_config"]["semantic"]["prompt_template"] = "{word}"
    else:
        payload["experiment_config"]["normalization_constant_score"] = .7
    path = tmp_path / "conflicting.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(FrozenConfigurationError):
        FrozenExperimentConfiguration.load(path)


def test_backend_config_change_is_part_of_frozen_guard(pipeline, data):
    pipeline.scorer.semantic.backend.config = pipeline.scorer.semantic.config
    frozen = FrozenExperimentConfiguration.from_development(pipeline, data.dataset_a.development)
    pipeline.scorer.semantic.backend.config = replace(pipeline.scorer.semantic.config, model="other-model")
    with pytest.raises(FrozenConfigurationError):
        frozen.assert_matches(pipeline)


def test_invalid_nested_weights_and_malformed_ranges(config):
    with pytest.raises(ValueError, match="weights"):
        RankingConfig("A1", 5, {"visual": 1})
    with pytest.raises(ValueError, match="ranges"):
        replace(config, normalization_strategy="min-max", normalization_ranges=((),))


def test_exact_installed_versions_recorded_without_loading_models():
    from importlib.metadata import version
    environment = environment_metadata()
    assert environment["packages"]["Pillow"] == version("Pillow")
    assert environment["packages"]["simplemma"] == version("simplemma")
    assert environment["python"] and environment["platform"]
