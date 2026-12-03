"""Model caching/device/version safeguards without network or real inference."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from vocabulary_ranking.config import ContextConfig, SemanticRelevanceConfig, DetectorConfig
from vocabulary_ranking.inference import runtime
from vocabulary_ranking.inference import commands
from vocabulary_ranking.__main__ import main


@pytest.mark.parametrize("cls", [ContextConfig, SemanticRelevanceConfig])
def test_official_revisions_are_immutable(cls):
    config = cls()
    assert len(config.revision) == 40
    assert config.device == "auto"
    for revision in ("main", "v1", "", "deadbeef"):
        with pytest.raises(ValueError):
            cls(revision=revision)


@pytest.mark.parametrize("cls", [ContextConfig, SemanticRelevanceConfig, DetectorConfig])
def test_cache_settings_validation(cls):
    with pytest.raises(ValueError):
        cls(cache_dir="")
    with pytest.raises(ValueError):
        cls(local_files_only="yes")


def test_shared_cache_and_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("VOCABULARY_MODEL_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    options = runtime.hf_kwargs(ContextConfig())
    assert options["cache_dir"] == str(tmp_path / "huggingface")
    assert options["local_files_only"] is True
    with pytest.raises(runtime.ModelSetupError, match="not cached"):
        runtime.yolo_checkpoint(DetectorConfig())


def test_missing_custom_checkpoint_never_downloads(tmp_path, monkeypatch):
    network = Mock(side_effect=AssertionError("Must not download"))
    monkeypatch.setattr(runtime, "urlopen", network)
    with pytest.raises(runtime.ModelSetupError, match="Custom YOLO checkpoint missing"):
        runtime.yolo_checkpoint(DetectorConfig(model=str(tmp_path / "other.pt")))
    network.assert_not_called()


def test_corrupted_yolo_cache(tmp_path):
    path = tmp_path / "yolo/v8.3.0/yolo11n.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupt")
    with pytest.raises(runtime.ModelSetupError, match="checksum mismatch"):
        runtime.yolo_checkpoint(DetectorConfig(cache_dir=str(tmp_path), local_files_only=True))


def test_first_run_download_atomic_and_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    from io import BytesIO
    payload = b"synthetic checkpoint"
    monkeypatch.setattr(runtime, "YOLO_SHA256", runtime.sha256(payload).hexdigest())
    download = Mock(return_value=BytesIO(payload))
    monkeypatch.setattr(runtime, "urlopen", download)
    config = DetectorConfig(cache_dir=str(tmp_path))
    assert runtime.yolo_checkpoint(config).read_bytes() == payload
    assert runtime.yolo_checkpoint(config).read_bytes() == payload
    download.assert_called_once()


def test_hf_attestation_rejects_changed_weights(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "pytorch_model.bin").write_bytes(b"weights")
    config = ContextConfig(model=str(snapshot), cache_dir=str(tmp_path / "cache"))
    first = runtime.hf_provenance(config)
    assert first == runtime.hf_provenance(config)
    (snapshot / "pytorch_model.bin").write_bytes(b"changed")
    with pytest.raises(runtime.ModelSetupError, match="checksum mismatch"):
        runtime.hf_provenance(config)


def test_dependency_failure_is_actionable(monkeypatch):
    monkeypatch.setattr(runtime, "import_module", Mock(side_effect=ImportError("missing")))
    with pytest.raises(runtime.ModelSetupError, match="docs/MODEL_SETUP.md"):
        runtime.dependency("torch")


@pytest.mark.parametrize("configured,available,count,expected", [
    ("cpu", True, 2, "cpu"), ("auto", True, 1, "cuda:0"),
    ("cuda:1", True, 2, "cuda:1"), ("cuda:2", True, 1, "cpu"), ("auto", False, 0, "cpu")])
def test_device_printed(configured, available, count, expected, capsys):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: count))
    assert runtime.selected_device(configured, torch) == expected
    assert expected in capsys.readouterr().err


def test_cli_dispatch(monkeypatch, tmp_path, capsys):
    download = Mock(return_value={"models": {}})
    monkeypatch.setattr(commands, "download_models", download)
    output = tmp_path / "output.json"
    assert main(["download-models", "--offline", "--device", "cpu", "--output", str(output)]) == 0
    download.assert_called_once_with(None, local_files_only=True, device="cpu")
    assert json.loads(output.read_text()) == {"models": {}}
    smoke = Mock(return_value={"caption": "fixture"})
    monkeypatch.setattr(commands, "smoke_test_models", smoke)
    assert main(["smoke-test-models", "--image", "test.png"]) == 0
    assert smoke.call_args.kwargs["local_files_only"] is True


def test_cli_error(monkeypatch, capsys):
    monkeypatch.setattr(commands, "download_models", Mock(side_effect=runtime.ModelSetupError("Dependency missing")))
    with pytest.raises(SystemExit) as exc:
        main(["download-models"])
    assert exc.value.code == 2
    assert "Dependency missing" in capsys.readouterr().err


def test_frozen_runtime_provenance_drift(pipeline, data):
    from vocabulary_ranking.evaluation.experiments import FrozenExperimentConfiguration, FrozenConfigurationError
    pipeline.detector.inference_metadata = {"weights_sha256": "known", "selected_device": "cpu"}
    frozen = FrozenExperimentConfiguration.from_development(pipeline, data.dataset_a.development)
    frozen.assert_matches(pipeline)
    pipeline.detector.inference_metadata = {"weights_sha256": "changed", "selected_device": "cpu"}
    with pytest.raises(FrozenConfigurationError, match="inference provenance"):
        frozen.assert_matches(pipeline)


from test_pipeline_integration import pipeline
from test_experiments import data


def test_checksum_is_checked_before_hf_model_loading(monkeypatch):
    from contextlib import nullcontext
    from vocabulary_ranking.context.captioning import BLIPCaptionBackend
    transformers = SimpleNamespace(BlipProcessor=Mock(), BlipForConditionalGeneration=Mock())
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), inference_mode=nullcontext)
    monkeypatch.setattr(runtime, "dependency", lambda name: transformers)
    monkeypatch.setattr(runtime, "prepare_hf_checkpoint", Mock(side_effect=runtime.ModelSetupError("checksum mismatch")))
    with pytest.raises(runtime.ModelSetupError, match="checksum mismatch"):
        BLIPCaptionBackend(ContextConfig(device="cpu"), torch_module=torch).load()
    transformers.BlipForConditionalGeneration.from_pretrained.assert_not_called()
