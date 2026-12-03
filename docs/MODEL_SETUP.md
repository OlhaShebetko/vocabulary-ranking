# Pretrained inference setup

No component is trained from scratch. Ranking and reference construction remain separate from inference. YOLO11n provides detected visual objects, BLIP generates context captions, and CLIP produces image/text embeddings for C_sem. C_ctx uses interpretable contextual evidence, not a second CLIP score.

## Exact model identities

| Component | Identifier | Pinned revision |
|---|---|---|
| YOLO | yolo11n.pt | ultralytics/assets release v8.3.0 |
| BLIP | Salesforce/blip-image-captioning-base | 82a37760796d32b1411fe092ab5d4e227313294b |
| CLIP | openai/clip-vit-base-patch32 | 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 |

YOLO checkpoint SHA-256: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

Sources: [YOLO release](https://github.com/ultralytics/assets/releases/tag/v8.3.0), [BLIP snapshot](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/82a37760796d32b1411fe092ab5d4e227313294b), [CLIP snapshot](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268).

Official Hugging Face model IDs require exact 40-character commit revisions; `main` is rejected. Changing a model revision requires an explicit new configuration and experiment snapshot. Custom local checkpoint paths are supported; they must exist and their hashes are recorded. Local directories have a declared revision and content hashes, but their provenance cannot be inferred from a remote commit automatically.

## Installation

For the audited macOS arm64 Python 3.14 environment, the exact resolved dependency versions are preserved in `requirements/inference-macos-arm64-py314.lock.txt`:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements/inference-macos-arm64-py314.lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

This lock is platform specific and version pinned; it is not a universal cross-platform wheel lock. For another CPU/CUDA environment, install a matching PyTorch/torchvision pair using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install `.[inference,dev]`. Preserve its full `pip freeze --exclude-editable` output with results. The package extras pin Transformers 4.57.6 and Ultralytics 8.3.221, constrain torch/torchvision, and provide the explicit hub dependency. CUDA wheel choice depends on the host driver; no CUDA environment was verified on this CPU host. Incompatible torchvision operators or missing optional vision dependencies cause actionable errors, not model substitution.

## First run and offline execution

```sh
.venv/bin/python -m vocabulary_ranking download-models --cache-dir .cache/models --device auto
.venv/bin/python -m vocabulary_ranking download-models --cache-dir .cache/models --offline
.venv/bin/python -m vocabulary_ranking smoke-test-models \
  --image data/cafe.jpg --cache-dir .cache/models --device cpu \
  --output .cache/models/smoke-result.json
```

The download command checks inference imports first, downloads only the pinned PyTorch weights plus processor/tokenizer configuration (not TensorFlow weights), and saves `.cache/models/manifest.json`. YOLO downloads atomically and is verified against the pinned SHA-256. The two default Hugging Face checkpoint SHA-256 values are also pinned in the source registry. Hugging Face caches immutable snapshots; first-use SHA-256 attestations are stored under `attestations/` and checked on subsequent loads. Do not edit cached weights. Corruption is an explicit error; no alternate revision is selected. Restore the original files or prepare a fresh cache deliberately.

Default cache: `.cache/models`, relative to the working directory. Set `VOCABULARY_MODEL_CACHE` to an absolute shared location, or set `cache_dir` separately in detector/context/semantic configuration. HF snapshots are under `huggingface/`; YOLO is under `yolo/v8.3.0/`. Cache and weight files are ignored by Git. Ultralytics settings are directed to the ignored cache unless `YOLO_CONFIG_DIR` was supplied.

`device="auto"` selects CUDA:0 when available and otherwise CPU. Explicit CPU disables CUDA probing. Explicit unavailable CUDA also falls back to CPU. Every adapter prints its resolved device to stderr. CPU is supported on this macOS host; MPS is not an experimental backend here.

Set `local_files_only=true` in **all three** component configurations for offline experiments, and use the same cache path. `HF_HUB_OFFLINE=1` additionally enforces cache-only behavior for these adapters. The smoke command defaults to offline; `--allow-download` explicitly permits first-run fetching. The download command's `--offline` validates an already prepared cache without contacting remote servers.

## Real integration verification

```sh
REAL_MODEL_SMOKE_IMAGE=data/cafe.jpg VOCABULARY_MODEL_CACHE="$PWD/.cache/models" \
  .venv/bin/python -m pytest -q -m integration tests/test_real_models_integration.py
```

This test runs actual YOLO, BLIP and CLIP on CPU and checks caption presence, finite cosine similarities, bounded semantic scores, selected devices and weight hashes. It is skipped unless explicitly enabled. Unit tests inject models/embeddings and never download weights. The smoke command emits objects, caption/context, and similarities/scores for `person dog cup street`; use `--words` to change that diagnostic list. These smoke outputs verify inference, not scientific ranking performance.

## Recorded provenance

RankingResult component configuration, experiment scenario metadata, ablation metadata, hyperparameter search metadata and frozen configuration artifacts carry inference provenance: model identifier, exact declared revision, actual weight SHA-256, selected device, torch/torchvision/Transformers/Ultralytics/hub versions and CUDA build version when applicable. Master experiment metadata embeds both scenario records. CSV metrics have companion JSON metadata/configuration artifacts; they do not repeat large provenance objects in every cell.

Injected mocks or never-loaded adapters are explicitly marked `injected_or_not_loaded`; a selected device/checksum is not invented. Frozen loaded-model provenance is checked alongside the mathematical configuration before final evaluation. When restoring a real frozen artifact, the guard initializes the configured models once and verifies their recorded device/weights before evaluating any test image. CUDA kernels/hardware can differ numerically even with pinned dependencies and greedy/eval inference; cross-platform bitwise equality is not claimed.
