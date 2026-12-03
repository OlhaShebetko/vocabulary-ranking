"""Full orchestration on tiny synthetic datasets with no real ML weights."""
from dataclasses import replace
import csv
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest
from test_experiments import data
from test_research_config import config, factory
from test_pipeline_integration import pipeline
from vocabulary_ranking.datasets import DataLeakageError, WeightSearchConfig, ExperimentConfig
from vocabulary_ranking.evaluation.experiments import _plain, FrozenExperimentConfiguration
from vocabulary_ranking.evaluation.protocol import ProtocolConfig, FullExperimentProtocol, load_protocol_config


@pytest.fixture
def protocol_config(config, data, tmp_path):
    for name, dataset in (("a", data.dataset_a.development.dataset), ("b", data.cross_domain_test.dataset)):
        (tmp_path / f"{name}.json").write_text(json.dumps(_plain(dataset)))
    return ProtocolConfig(tmp_path / "a.json", tmp_path / "b.json", tmp_path / "manifest.json",
                          tmp_path / "results", (config, replace(config, cefr=replace(config.cefr, decay_lambda=.5))),
                          WeightSearchConfig(number_of_trials=2))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("normalization", ["identity", "min-max"])
def test_full_protocol_outputs_same_config_and_actual_report(protocol_config, factory, normalization):
    candidates = tuple(replace(c, normalization_strategy=normalization) for c in protocol_config.candidates)
    cfg = replace(protocol_config, candidates=candidates,
                  weight_search=replace(protocol_config.weight_search, cv_folds=2))
    frozen = FullExperimentProtocol(cfg, pipeline_factory=factory).run()
    final = cfg.output_dir / "final"
    for filename in ("internal_test.csv", "cross_domain_test.csv", "baselines.csv", "ablation.csv", "config.json", "metadata.json", "report.md"):
        assert (final / filename).is_file()
    internal, external = rows(final / "internal_test.csv"), rows(final / "cross_domain_test.csv")
    assert len(internal) == len(external) == 5
    assert {r["ranking_method"] for r in internal} == {"visual", "semantic", "cefr", "educational", "proposed"}
    assert all(r["n_samples"] == "2" for r in internal)
    assert all(r["n_samples"] == "3" for r in external)
    assert len(rows(final / "baselines.csv")) == 8
    ablation = rows(final / "ablation.csv")
    assert len(ablation) == 15
    assert {r["phase"] for r in ablation} == {"development", "internal_test", "cross_domain_test"}
    for name in ("M1", "M2", "M3", "M4", "Proposed"):
        assert len({r["weights"] for r in ablation if r["configuration"] == name}) == 1
    metadata = json.loads((final / "metadata.json").read_text())
    assert not metadata["test_tuning_allowed"]
    assert metadata["internal_test"]["configuration_hash"] == metadata["cross_domain_test"]["configuration_hash"] == frozen.configuration_hash
    assert FrozenExperimentConfiguration.load(final / "config.json") == frozen
    assert FrozenExperimentConfiguration.load(cfg.output_dir / "final_config.json") == frozen
    report = (final / "report.md").read_text()
    assert "IN-DOMAIN PERFORMANCE" in report and "CROSS-DOMAIN PERFORMANCE" in report
    for row in (*internal, *external):
        assert f"{float(row['ndcg']):.6f}" in report
    history = rows(cfg.output_dir / "tuning/hyperparameter_search.csv")
    assert len(history) == 3
    assert all(r["split"] == "development" for r in history)
    # A frozen directory cannot initiate another tuning cycle.
    with pytest.raises(DataLeakageError, match="frozen"):
        FullExperimentProtocol(cfg, pipeline_factory=Mock()).run()


def test_same_seed_same_selection_and_reused_split(protocol_config, factory):
    first = FullExperimentProtocol(protocol_config, pipeline_factory=factory).run()
    manifest = protocol_config.split_manifest.read_bytes()
    second_cfg = replace(protocol_config, output_dir=protocol_config.output_dir.parent / "second")
    second = FullExperimentProtocol(second_cfg, pipeline_factory=factory).run()
    assert first.configuration_hash == second.configuration_hash
    assert protocol_config.split_manifest.read_bytes() == manifest


def test_a_b_overlap_rejected_before_tuning(protocol_config):
    b = json.loads(protocol_config.dataset_b.read_text())
    a = json.loads(protocol_config.dataset_a.read_text())
    b["samples"][0]["sample_id"] = a["samples"][0]["sample_id"]
    protocol_config.dataset_b.write_text(json.dumps(b))
    factory = Mock()
    with pytest.raises(DataLeakageError):
        FullExperimentProtocol(protocol_config, pipeline_factory=factory).run()
    factory.assert_not_called()
    assert not protocol_config.output_dir.exists()


def test_config_relative_paths_candidates_and_cli_help(protocol_config, tmp_path):
    payload = {"dataset_a": "a.json", "dataset_b": "b.json", "split_manifest": "manifest.json",
               "output_dir": "results", "experiment": protocol_config.candidates[0].to_dict(),
               "parameter_candidates": [{"detector": {"confidence_threshold": .4}}],
               "weight_search": {"number_of_trials": 2}}
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(payload))
    loaded = load_protocol_config(path)
    assert loaded.dataset_a == protocol_config.dataset_a
    assert loaded.candidates[1].detector.confidence_threshold == .4
    assert loaded.candidates[1].detector.model == loaded.candidates[0].detector.model
    completed = subprocess.run([sys.executable, "scripts/run_full_experiment.py", "--help"], capture_output=True, text=True)
    assert completed.returncode == 0
    assert "--config" in completed.stdout
