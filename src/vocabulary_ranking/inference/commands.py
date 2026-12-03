"""Explicit model preparation and real, non-mocked inference smoke commands."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from ..config import DetectorConfig, ContextConfig, SemanticRelevanceConfig
from .runtime import (ModelSetupError, cache_root, dependency, hf_provenance,
                      yolo_checkpoint, file_hash, YOLO_REVISION, runtime_versions, selected_device)


def download_models(cache_dir=None, *, local_files_only=False, device="auto"):
    """Cache exact official checkpoints; do not train or instantiate large models."""
    DetectorConfig(device=device, cache_dir=cache_dir)
    torch = dependency("torch")
    transformers = dependency("transformers")
    dependency("ultralytics")
    # Detect optional-dependency import failures before downloading gigabytes.
    try:
        for name in ("BlipProcessor", "BlipForConditionalGeneration", "CLIPProcessor", "CLIPModel"):
            getattr(transformers, name)
    except (ImportError, RuntimeError, AttributeError, OSError) as exc:
        raise ModelSetupError(f"Transformers vision dependencies are incompatible: {exc}") from exc
    selected = selected_device(device, torch)
    root = cache_root(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    detector = DetectorConfig(cache_dir=str(root), local_files_only=local_files_only, device=device)
    path = yolo_checkpoint(detector)
    records = {"yolo": {"model_identifier": detector.model, "revision": YOLO_REVISION,
                         "weights_sha256": file_hash(path), "checkpoint_path": str(path)}}
    hub = dependency("huggingface_hub")
    for name, config in (("blip", ContextConfig(cache_dir=str(root), local_files_only=local_files_only)),
                         ("clip", SemanticRelevanceConfig(cache_dir=str(root), local_files_only=local_files_only))):
        try:
            hub.snapshot_download(config.model, revision=config.revision,
                cache_dir=str(root / "huggingface"), local_files_only=local_files_only,
                allow_patterns=["*.json", "*.txt", "*.model", "pytorch_model*.bin"])
        except Exception as exc:
            raise ModelSetupError(f"Download/cache validation failed for {config.model}@{config.revision}: {exc}") from exc
        records[name] = hf_provenance(config)
        if not records[name]["weights_sha256"]:
            raise ModelSetupError(f"Snapshot has no PyTorch weights: {config.model}")
    manifest = {"models": records, **runtime_versions(), "selected_device": selected,
                "prepared_at": datetime.now(timezone.utc).isoformat()}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def smoke_test_models(image_path, *, cache_dir=None, device="auto", local_files_only=True,
                      words=("person", "dog", "cup", "street")):
    """Run the actual YOLO, BLIP and CLIP adapters; no injected doubles."""
    from ..vision.preprocessing import load_image
    from ..vision.detection import YOLOObjectDetector
    from ..context.analyzer import CaptionContextAnalyzer
    from ..criteria.semantic import SemanticRelevanceScorer
    from ..models import VocabularyCandidate
    image = load_image(image_path)
    root = str(cache_root(cache_dir))
    options = dict(cache_dir=root, device=device, local_files_only=local_files_only)
    detector = YOLOObjectDetector(DetectorConfig(**options))
    analyzer = CaptionContextAnalyzer(ContextConfig(**options))
    semantic = SemanticRelevanceScorer(SemanticRelevanceConfig(**options))
    objects = detector.detect(image)
    context = analyzer.analyze(image, objects)
    candidates = [VocabularyCandidate(word) for word in words]
    if not candidates:
        raise ValueError("At least one CLIP candidate word is required")
    scores = semantic.evaluate_batch(candidates, image)
    return {"image": str(Path(image_path).resolve()), "detected_objects": [asdict(o) for o in objects],
            "caption": context.caption, "context": asdict(context),
            "clip": [{"word": c.word, **asdict(s)} for c, s in zip(candidates, scores)],
            "inference": {**runtime_versions(), "models": {"yolo": detector.inference_metadata,
                "blip": analyzer.backend.inference_metadata, "clip": semantic.backend.inference_metadata}}}


def main(command, argv):
    parser = argparse.ArgumentParser(description=command)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="auto")
    if command == "download-models":
        parser.add_argument("--offline", action="store_true", help="Validate existing cache without network")
    else:
        parser.add_argument("--image", required=True)
        parser.add_argument("--allow-download", action="store_true", help="Allow first-run downloads (default: offline)")
        parser.add_argument("--words", nargs="+", default=["person", "dog", "cup", "street"])
    parser.add_argument("--output", help="Write JSON smoke result or download manifest")
    args = parser.parse_args(argv)
    try:
        if command == "download-models":
            result = download_models(args.cache_dir, local_files_only=args.offline, device=args.device)
        else:
            result = smoke_test_models(args.image, cache_dir=args.cache_dir, device=args.device,
                                      local_files_only=not args.allow_download, words=args.words)
        rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n"
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        if command == "smoke-test-models":
            grouped = {}
            for obj in result.get("detected_objects", []):
                label = obj["label"]
                item = grouped.setdefault(label, {"instances": 0, "max_confidence": 0.0})
                item["instances"] += 1
                item["max_confidence"] = max(item["max_confidence"], obj["confidence"])
            context = result.get("context", {})
            compact = {"detected_objects": grouped, "caption": result.get("caption"),
                       "context": {k: context.get(k, []) for k in ("scene_labels", "actions", "roles", "attributes", "related_concepts")},
                       "clip": result.get("clip", []),
                       "devices": {k: v.get("selected_device") for k, v in result.get("inference", {}).get("models", {}).items()}}
            print(json.dumps(compact, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(rendered, end="")
    except (ModelSetupError, OSError, ValueError) as exc:
        parser.exit(2, f"Model setup/inference failed: {exc}\n")
    return 0
