# Scientific run failure diagnosis and recovery — 2026-10-10

The scientific experiment is **not complete**. No full experiment was rerun during
this diagnosis. Existing `results/scientific-coco-sun-v1` outputs were inspected
and retained; SHA-256 inventory of all 18 existing files is in
`results/failure-diagnosis/persisted_run_inventory.json`.

## Cause and exact incompatible files

All 7,000 physical images were decoded with the actual runtime
`vision.preprocessing.load_image` function, rather than only Pillow `verify()`.
COCO: 5,000 valid images. SUN397 initially had five decodable files whose encoded
format disagreed with `.jpg`:

| Original relative path under `data/SUN397_subset` | Actual format | Group ID |
| --- | --- | --- |
| `c/cemetery/sun_ahusgjbugsgvvxxl.jpg` | PNG | `sun397_c017607e2e23ce033216c168` |
| `f/fastfood_restaurant/sun_aplvzfbmtqtbsvbx.jpg` | GIF | `sun397_990d254e6f3cc1faf4cc2830` |
| `j/jacuzzi/indoor/sun_bvjhasmktepeossy.jpg` | PNG | `sun397_d8c6155ec460038fe6e612d5` |
| `p/poolroom/establishment/sun_bphcmtmyhrlhvach.jpg` | PNG | `sun397_fa727a6c792ef85e2378d25a` |
| `w/wine_cellar/bottle_storage/sun_avnttpxamufejbfe.jpg` | GIF | `sun397_45bbdb69948cf86fec47323a` |

Absolute paths and all affected A2/B1/B2 sample IDs are recorded in
`results/failure-diagnosis/initial_image_audit.json` and `strict_before.json`.
The original crash path was **not persisted in the available output files**.
The cemetery A2 sample is the first incompatible image in Dataset B's current
iteration order (sample index 1,392, after 464 physical images) and would be
the first strict-loader failure in that order. These preceding counts describe
the deterministic order, not persisted or recoverable inference.
That identifies the likely stopping point, not forensic proof of the original
exception's sample. No original execution log with that path was found.

The preparation builder previously ran Pillow verification/full decoding, which
accepts an image regardless of filename suffix. Its `missing_corrupt_files: []`
was therefore consistent with its weaker checks, but incompatible with runtime's
additional format/extension agreement requirement. The builder now calls the
same runtime loader, also rejecting animated/pixel-limit-invalid images.

## Repair and strict preflight

Only the prepared SUN copy was repaired. The five static files became matching
`.png` files containing precisely the original EXIF-oriented RGB pixels, verified
byte for byte. Original files, Dataset B JSON and original compact manifest were
backed up in `results/failure-diagnosis/original_preparation/`. The repair journal
records original/new file SHA-256, paths, format and verified pixel equality.
Dataset B image paths/hashes and compact manifest paths/hashes/sizes were updated.
Sample/group IDs, target levels, categories, references and selected image
population did not change. Original relative paths are retained for stable group
identity when the compact directory is rebuilt. Original archive provenance remains intact.

After repair the full runtime audit passed:

| Dataset | Physical images | Valid | Missing | Corrupt | Extension mismatch | Unreadable | Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 5,000 | 5,000 | 0 | 0 | 0 | 0 | 0 |
| SUN397 | 2,000 | 2,000 | 0 | 0 | 0 | 0 | 0 |

`results/failure-diagnosis/strict_after.json` is the machine-readable result.
The compact manifest also validated: 100 categories, 20 images each, 2,000 unique
images. Dataset A's fingerprint still matches the frozen development origin;
the original split manifest was reused and cross-dataset independence validated.

Repeat only the strict audit, without inference:

```bash
.venv/bin/python scripts/audit_dataset_images.py
```

Do not request repair again: the files are already repaired. The repair command
fails rather than overwriting an existing backup or destination.

## Recoverable state

Frozen configuration hash:
`c6d85c2d793a3e434fbf6958619fdb005014b48f1be72483a5179da9b9edb8f7`.

- Parameter selection and final weight selection: five history rows; weight search:
  102 rows (equal/expert plus 100 trials). Frozen configuration is persisted.
- Development ablation: 12,000 CEFR samples / 4,000 images, five configurations,
  60,000 per-sample metric rows and summary/metadata persisted.
- Internal evaluation: 3,000 CEFR samples / 1,000 images, five methods,
  15,000 per-sample metric rows, summaries, image metrics, paired comparisons and
  metadata persisted and structurally validated.
- Cross-domain evaluation: no persisted completed report or inference matrices.
  Any inference completed before its crash was held in memory and is unrecoverable.
- Internal and cross-domain **test ablation** were not persisted. Internal ablation
  needs fresh inference because internal metric CSVs do not contain criterion
  matrices. Cross-domain ablation can reuse newly checkpointed cross-domain matrices.

There is no honest inference count or elapsed-time estimate for the unsaved
cross-domain portion. Recoverable-state details are in
`results/failure-diagnosis/recoverable_state.json`.

## Resume semantics and next command

Previously the master script refused any already-frozen run and had no safe
resume. It now accepts explicit `--resume`:

```bash
HF_HUB_OFFLINE=1 VOCABULARY_MODEL_CACHE="$PWD/.cache/models" \
  .venv/bin/python scripts/run_full_experiment.py \
  --config configs/experiment.real.json --resume \
  >> results/scientific-coco-sun-v1-resume.log 2>&1
```

This resumes the **frozen evaluation lifecycle**, rather than restarting tuning.
It reuses the completed development ablation and internal evaluation. It computes
6,000 cross-domain CEFR samples for 2,000 images, then missing test ablations.
Internal ablation requires 3,000 new criterion matrices; cross-domain ablation
reuses its 6,000 newly saved matrices. All actual work remains subject to runtime
validation and frozen model/device/weights checks. This command was not executed
on the real experiment during this hardening pass.

Checkpoints are local JSON criterion matrices, not reconstructed from metric
CSVs or model predictions used as references. Every completed matrix is flushed
and atomically renamed; `.partial` files are never counted as complete. CSV stage
outputs and frozen snapshots are also atomically published. Stage completion
requires complete sample × method/configuration coverage and matching metadata.
Completed stage file hashes are sealed before later stages begin.

Run binding includes declared protocol/configuration, both dataset fingerprints
and JSON hashes, physical image hashes, split-manifest hash, random seed, lexical
resource hashes, Python/dependency versions and implementation source hashes.
Each matrix key additionally includes full pipeline settings, actual model
revisions/weight checksums/device provenance, image path/hash, level and K.
Configuration changes, damaged completed files, changed datasets/splits/seeds or
changed preprocessing/code/dependencies fail closed. Run logs show reusable and
remaining samples/images for each inference phase.

The legacy run has no checkpoint binding. On its first explicit resume, the
saved freeze and completed reports are checked against Dataset A's fingerprint,
partition IDs, seed and frozen configuration, then bound to the now-repaired B.
Subsequent resumes require the same exact binding. No test metrics select
parameters; a frozen resume never invokes parameter search, weight optimization,
normalization fitting or development model selection. Do not edit configurations,
references, images, source code or the environment between compatible resumes.

## Verification performed

The complete test suite passed: **718 tests passed**, with opt-in
cached real YOLO/BLIP/CLIP integration tests enabled. A real CPU pipeline
checkpoint round-trip verifies that a second identical request returns the same
criterion matrix without repeating inference. Synthetic tests cover decodable
extension mismatches, corruption/missing files, strict builder/preflight parity,
lossless PNG/GIF repair, interruption and resume, altered-image/checkpoint
rejection, and frozen resume that cannot retune. Compilation and whitespace
checks passed. This is engineering verification, not completion of the scientific
COCO/SUN experiment.
