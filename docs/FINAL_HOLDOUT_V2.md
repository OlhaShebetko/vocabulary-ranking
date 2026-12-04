# v2 final blind holdout boundary

This holdout is created before v2 method changes. The original COCO val2017 internal test and SUN397 results have already been inspected and cannot serve as new independent final tests for an adaptive v2.

## Permitted development data

Only the original Dataset A **development** partition from `data/splits/dataset_a_split.json`, its official annotations/references, development-only diagnostics and grouped development CV may inform v2 parameter/model selection. Original COCO internal-test data, SUN397 and the new final holdout must not inform weight, threshold, model, candidate-generation, context-extraction, normalization or ablation-based selection.

Existing v1 results remain diagnostic evidence. Do not treat observed v1 test improvements as a v2 selection objective.

## Selection and validation

`datasets/holdout.py` reads official `instances_train2017.json` and `captions_train2017.json`. Each image's primary stratum is the globally rarest official object category present in it, with alphabetical ties; images without objects form a separate stratum. This approximates multi-label category stratification without breaking image groups.

All annotated train images are checked using the same `vision.preprocessing.load_image` used at runtime, including full decoding, EXIF handling, matching file extension and encoded format, and encoded dimensions against annotations. Invalid files are excluded and recorded. Actual SHA-256 values are calculated for the existing Dataset A/B physical images and checked against their recorded hashes. Train images sharing those hashes are excluded; exact duplicates within train retain only the smallest official image ID. These are data-validity/leakage exclusions, never model-outcome exclusions.

Eligible images receive proportional stratum quotas. Floor each quota, then assign the remaining slots by descending fractional remainder and alphabetical stratum tie-break. A private Python `Random(42)` shuffles sorted image IDs within sorted strata. Take each quota, then sort selected IDs. Tiny strata can receive no image. Input ordering does not affect selection. Exactly 2,000 physical images are chosen before expansion into A2/B1/B2; all variants share an image group and hash.

Two official train annotations have zero-height boxes. Their official category presence is retained because reference-v1 uses labels, not geometry. Negative/nonfinite boxes are rejected. No detection scoring or v1 builder behavior changes.

No captions, lexical coverage, reference cardinalities, predictions or performance metrics enter selection. After selection, the unchanged `AnnotationReferenceBuilder` constructs independent references:

`g(w,L) = (2*object_presence(w) + human_caption_fraction(w)) * max(0, 1 - abs(CEFR(w)-L)/2)`.

The existing normalization, lexical resources, unknown-word omissions and multiword behavior are retained. `reference_statistics.json` reports cardinalities only, never ranking performance.

## Near-duplicate candidates

Pillow implements a reproducible 64-bit horizontal dHash: runtime EXIF-oriented RGB, grayscale, bilinear resize to 9×8, adjacent pixel comparisons. Selected images are compared with all v1 physical images and one another; Hamming distance ≤4 is reported in `near_duplicate_candidates.csv`. These coarse perceptual matches are **review candidates**, not proof of duplication. No match is silently removed or used for selecting easier images. Pillow version is recorded. Exact SHA-256 overlap must be zero.

## Freeze and safeguards

`data/final_holdout_v2/` is published atomically from a staging directory and is never regenerated in place. It contains the dataset, image hashes, selection metadata/exclusions, reference statistics, perceptual candidates, manifest and `manifest.sha256`. The manifest seals artifact hashes, source annotation/resource/dataset hashes, selected image IDs/paths/hashes, seed, algorithm, code hashes and dependency versions. The selected original image bytes remain at their train2017 paths; no conversion or rewriting occurs.

Verification checks the seal, all artifact hashes, grouping/counts, annotation/resources, original dataset JSON files and optionally strict image validation/hash values. The dataset loader verifies the seal before loading `final_holdout.json`. Role `final_blind_holdout` and split `final_blind_holdout` cannot be relabeled as development through normal partition APIs. Weight optimization, hyperparameter/threshold callbacks, grouped development splitting/CV, protected normalization fitting and development ablation are rejected before computation. Current experiment/ablation runners also reject this new split; the final sealed evaluation is implemented separately in `v2/final_evaluation.py` and `scripts/evaluate_v2_final.py`, requiring the original sealed inputs.

Hashes provide tamper evidence, not protection against someone deliberately rewriting both a manifest and its seal. Archive the published manifest hash independently (for example in the thesis protocol or version control). Keep frozen reference resources and source files available for verification. Low-level numeric fitting APIs cannot infer data provenance from arrays; always use the protected dataset-aware tuning APIs.

## Commands

Create once (already performed for the real files when the creation report confirms success):

```bash
.venv/bin/python -u scripts/prepare_final_holdout.py \
  --train-root data/raw/coco/train2017 \
  --annotations data/raw/coco/annotations \
  --output data/final_holdout_v2 \
  --seed 42 --workers 8
```

Verify without inference:

```bash
.venv/bin/python scripts/prepare_final_holdout.py --verify --output data/final_holdout_v2
.venv/bin/python -m pytest -q tests/test_final_holdout.py
```

Do not run models, baselines, ablations or final performance metrics on this holdout during v2 development. Final evaluation requires the explicitly frozen v2 configuration and the dedicated sealed evaluation path. The historical evaluation has been completed; a reused holdout is no longer untouched for subsequent adaptive studies. Portable inference does not bypass this boundary.

## Published identity list

`data/manifests/coco_train2017_holdout_images.csv` records the 2000 selected image IDs, original relative filenames and hashes without reference labels. It is not a replacement for the historical sealed manifest.
