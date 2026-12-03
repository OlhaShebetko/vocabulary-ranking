"""Device selection, pinned checkpoint caching and auditable runtime metadata."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version, PackageNotFoundError
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

BLIP_REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
YOLO_REVISION = "ultralytics/assets:v8.3.0"
YOLO_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
HF_WEIGHT_HASHES = {
    ("Salesforce/blip-image-captioning-base", BLIP_REVISION): "d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767",
    ("openai/clip-vit-base-patch32", CLIP_REVISION): "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
}
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
logger = logging.getLogger(__name__)


class ModelSetupError(RuntimeError):
    """Actionable dependency/cache/checkpoint failure, with original cause retained."""


def dependency(name):
    if name == "ultralytics":
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_root() / "ultralytics"))
    try:
        return import_module(name)
    except (ImportError, OSError, RuntimeError) as exc:
        raise ModelSetupError(f"Cannot import {name}: {exc}. Install the inference dependencies using docs/MODEL_SETUP.md; check torch/torchvision compatibility.") from exc


def cache_root(configured=None):
    return Path(configured or os.environ.get("VOCABULARY_MODEL_CACHE", ".cache/models")).expanduser().resolve()


def offline(config):
    return config.local_files_only or os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}


def validate_settings(config):
    if config.cache_dir is not None and (not isinstance(config.cache_dir, str) or not config.cache_dir.strip()):
        raise ValueError("cache_dir must be a nonempty string or None")
    if not isinstance(config.local_files_only, bool):
        raise ValueError("local_files_only must be boolean")
    if hasattr(config, "revision") and config.model in {"Salesforce/blip-image-captioning-base", "openai/clip-vit-base-patch32"} and not re.fullmatch(r"[0-9a-f]{40}", config.revision):
        raise ValueError("Official model revision must be an exact 40-character commit, not a branch/tag")


def selected_device(configured, torch):
    device = "cpu"
    if configured != "cpu" and torch.cuda.is_available():
        index = int(configured.split(":")[1]) if ":" in configured else 0
        if index < torch.cuda.device_count():
            device = f"cuda:{index}"
    logger.info("Selected inference device: %s (requested %s)", device, configured)
    print(f"Selected inference device: {device} (requested {configured})", file=__import__('sys').stderr)
    return device


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def yolo_checkpoint(config):
    if config.model != "yolo11n.pt":
        path = Path(config.model).expanduser().resolve()
        if not path.is_file():
            raise ModelSetupError(f"Custom YOLO checkpoint missing: {path}; automatic model substitution is disabled")
        return path
    path = cache_root(config.cache_dir) / "yolo" / "v8.3.0" / "yolo11n.pt"
    if not path.is_file():
        if offline(config):
            raise ModelSetupError(f"YOLO11n is not cached at {path}. Run download-models online first.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(YOLO_URL, timeout=60) as response:
                    while block := response.read(1024 * 1024):
                        stream.write(block)
            if file_hash(temporary) != YOLO_SHA256:
                raise ModelSetupError("Downloaded YOLO11n checksum differs from the pinned checkpoint")
            temporary.replace(path)
        except (OSError, TimeoutError) as exc:
            raise ModelSetupError(f"YOLO download failed: {exc}; run download-models with network access") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if file_hash(path) != YOLO_SHA256:
        raise ModelSetupError(f"Cached YOLO11n checksum mismatch: {path}; checkpoint was modified or corrupted")
    return path


def hf_kwargs(config):
    kwargs = dict(revision=config.revision, local_files_only=offline(config))
    # Preserve local directory loading and Hugging Face's standard cache unless explicitly configured.
    if config.model in {"Salesforce/blip-image-captioning-base", "openai/clip-vit-base-patch32"} or config.cache_dir is not None or os.environ.get("VOCABULARY_MODEL_CACHE"):
        kwargs["cache_dir"] = str(cache_root(config.cache_dir) / "huggingface")
    return kwargs


def prepare_hf_checkpoint(config):
    """Download/resolve and hash the checkpoint before PyTorch deserialization."""
    if not Path(config.model).is_dir():
        kwargs = hf_kwargs(config)
        try:
            dependency("huggingface_hub").snapshot_download(config.model,
                revision=config.revision, cache_dir=kwargs.get("cache_dir"),
                local_files_only=kwargs["local_files_only"],
                allow_patterns=["*.json", "*.txt", "*.model", "pytorch_model*.bin"])
        except Exception as exc:
            raise ModelSetupError(f"Cannot prepare {config.model}@{config.revision}: {exc}. Run download-models online first.") from exc
    return hf_provenance(config)


def hf_provenance(config):
    """Resolve only existing pinned snapshots; never download while collecting metadata."""
    path = Path(config.model)
    if not path.is_dir():
        hub = dependency("huggingface_hub")
        kwargs = hf_kwargs(config)
        try:
            path = Path(hub.snapshot_download(config.model, revision=config.revision,
                          cache_dir=kwargs.get("cache_dir"), local_files_only=True))
        except Exception as exc:
            raise ModelSetupError(f"Cannot identify cached snapshot for {config.model}@{config.revision}: {exc}") from exc
    hashes = {str(p.relative_to(path)): file_hash(p) for p in sorted(path.rglob("*"))
              if p.is_file() and p.suffix in {".bin", ".safetensors"}}
    expected = HF_WEIGHT_HASHES.get((config.model, config.revision))
    if expected is not None and hashes.get("pytorch_model.bin") != expected:
        raise ModelSetupError(f"Pinned checkpoint checksum mismatch: {config.model}@{config.revision}")
    record = {"model_identifier": config.model, "revision": config.revision,
              "weights_sha256": hashes, "snapshot_path": str(path.resolve())}
    if not hashes:
        raise ModelSetupError(f"No checkpoint weights found in {path}")
    # First-use attestation also protects later offline runs from cache corruption.
    root = cache_root(config.cache_dir)
    token = sha256(f"{config.model}@{config.revision}".encode()).hexdigest()
    attestation = root / "attestations" / f"{token}.json"
    if attestation.exists():
        previous = json.loads(attestation.read_text())
        if previous["weights_sha256"] != hashes:
            raise ModelSetupError(f"Cached weights changed for {config.model}@{config.revision}; checksum mismatch")
    else:
        attestation.parent.mkdir(parents=True, exist_ok=True)
        attestation.write_text(json.dumps(record, indent=2) + "\n")
    return record


def runtime_versions():
    packages = {}
    for name in ("torch", "transformers", "ultralytics", "torchvision", "huggingface_hub"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    import sys
    torch = sys.modules.get("torch")
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    return {"packages": packages, "cuda_version": cuda if isinstance(cuda, str) else None}


def pipeline_inference_metadata(pipeline):
    """Collect actual adapter provenance; injected test doubles are explicitly unverified."""
    components = {"yolo": pipeline.detector,
                  "blip": getattr(pipeline.context_analyzer, "backend", None),
                  "clip": getattr(getattr(pipeline.scorer, "semantic", None), "backend", None)}
    models = {}
    for name, component in components.items():
        record = getattr(component, "inference_metadata", None)
        if isinstance(record, dict):
            models[name] = record
        else:
            config = getattr(component, "config", None)
            identifier = getattr(config, "model", None)
            revision = getattr(config, "revision", None)
            models[name] = {"status": "injected_or_not_loaded", "selected_device": None,
                            "model_identifier": identifier if isinstance(identifier, str) else None,
                            "revision": (YOLO_REVISION if identifier == "yolo11n.pt" else revision) if isinstance(identifier, str) else None,
                            "weights_sha256": None}
    return {**runtime_versions(), "models": models}
