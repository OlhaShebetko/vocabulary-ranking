# Reproducible experiment runbook

Run from the repository root. These commands define the real protocol; they are **not evidence that the complete real experiment has been executed**. The final audit verified real local model inference and synthetic orchestration. Full COCO/SUN inputs must be supplied separately. Do not lower the expected COCO count to make incomplete real data pass.

## 1. Create the environment

For the audited macOS arm64 / Python 3.14 environment:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
```

Use the existing environment if already created. For other platforms/CUDA, follow [MODEL_SETUP.md](MODEL_SETUP.md) and preserve a separate compatible torch/torchvision lock; the macOS lock is not portable.

## 2. Install dependencies

```sh
python -m pip install -r requirements/inference-macos-arm64-py314.lock.txt
python -m pip install --no-deps -e .
python -m pip check
```

All subsequent commands use this activated environment. Cached weights and `.venv` are ignored by Git.

## 3. Prepare lexical resources

Set the input paths to the downloaded official files. EFLLex source is <https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv>; SUBTLEX-US source/provenance and mapping rules are in [data/README.md](../data/README.md). SUBTL_WF is the required frequency field. Keep the original files and hashes.

```sh
export EFLLEX_RAW=/absolute/path/to/EFLLex.tsv
export SUBTLEX_RAW=/absolute/path/to/subtlexus2.zip
python -m vocabulary_ranking prepare-lexical-resources \
  --efllex "$EFLLEX_RAW" --subtlex-us "$SUBTLEX_RAW" --output-dir data
```

Use a new resource output directory if deliberately changing resources for a new study; never replace resources underneath a frozen study. Output: cefr.csv, lexical_statistics.csv, efllex_profiles.csv and lexical_resources.metadata.json. Malformed rows fail by default. Do not use `--skip-malformed` without documenting the decision.

## 4. Prepare Dataset A and 5. prepare Dataset B

The existing builder prepares **both datasets together** so A/B SHA-256 overlap is checked before publication. There are no separate pretend A-only/B-only command flags. Supply all official COCO val2017 images/annotations and the complete SUN397 directory layout:

```sh
export COCO_VAL2017=/absolute/path/to/coco/val2017
export COCO_ANNOTATIONS=/absolute/path/to/annotations_trainval2017/annotations
# The Hugging Face mirror is a model-type repository with a monolithic archive.
# Default design remains 100 categories x 20 images; full archive transfer is required.
unset HF_HUB_OFFLINE
python -m vocabulary_ranking download-sun397 \
  --output-dir data/SUN397_subset --cache-dir .cache/datasets \
  --seed 42 --categories 100 --per-category 20 \
  --coco-val2017 "$COCO_VAL2017" --delete-archive
export SUN397_ROOT="$PWD/data/SUN397_subset"
python scripts/prepare_image_datasets.py \
  --coco-val2017 "$COCO_VAL2017" \
  --coco-annotations "$COCO_ANNOTATIONS" \
  --sun397 "$SUN397_ROOT" \
  --cefr-lexicon data/cefr.csv --lexical-statistics data/lexical_statistics.csv \
  --expected-coco-images 5000 --sun-categories 100 --sun-per-category 20 \
  --seed 42 --output-dir data
```

This also creates the deterministic image-level split **before** expansion. Expected physical-image counts: A=5,000, development=4,000, internal=1,000; B=2,000. A/B expand into A2/B1/B2, producing 15,000/6,000 image-level samples respectively. Outputs: data/dataset_a.json, data/dataset_b.json, data/splits/dataset_a_split.json, data/dataset_statistics.json. Existing mismatched output/manifests are rejected.

The SUN command downloads/caches the full **39,077,296,924-byte** SUN397.tar.gz
from `zhengli97/SUN397_Dataset` at commit
`99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a` (repo_type=model), verifies its published
SHA-256, scans it twice sequentially, and writes only the selected compact tree.
`--delete-archive` removes only this command's dedicated cached archive after
successful extraction/hash/overlap validation. Omit it to retain the archive for
another seed; no full extraction is created. Allow disk space for the archive
plus the selected images during preparation. Individual image retrieval is not
exposed by this mirror's monolithic gzip archive.

`ClassName.txt` retains **all original categories**, while only selected category
image files are extracted. This preserves the original seeded category sampler;
a compact manifest seals the seed/category/image counts and hashes. A subsequent
same-settings command validates/reuses the compact tree even if the archive was
deleted. Different settings require a new output directory and the archive.
Do not manually trim the class list or rerandomize the compact subset.

`--coco-val2017` checks raw COCO file SHA-256 overlap before publishing the SUN
subset; the combined builder subsequently validates complete COCO metadata/counts
and A/B independence again. Alternatively supply `--dataset-a data/dataset_a.json`.
If neither input is available, the SUN command explicitly records overlap as
**not_checked**; the combined builder must still pass before any experiment.
Detailed acquisition/provenance: [SUN397_ACQUISITION.md](SUN397_ACQUISITION.md).

Automatic A references use official objects and human captions. Automatic B references support **scene-label retrieval only**. For a richer predeclared SUN validation subset, import independent human judgments into a separate B dataset and change the B path in a new protocol configuration before evaluation:

```sh
python scripts/prepare_ground_truth.py --dataset data/dataset_b.json \
  --human-judgments /absolute/path/to/sun_judgments.csv --human-only \
  --output data/dataset_b_human_subset.json
```

Do not merge differently scoped labels into one scientific claim. Never tune using these human B judgments or results.

## 6. Download and cache models

```sh
export VOCABULARY_MODEL_CACHE="$PWD/.cache/models"
python -m vocabulary_ranking download-models --cache-dir "$VOCABULARY_MODEL_CACHE" --device auto
python -m vocabulary_ranking download-models --cache-dir "$VOCABULARY_MODEL_CACHE" --offline
export HF_HUB_OFFLINE=1
```

The second command verifies the cache. Commit pins and weight hashes are listed in MODEL_SETUP.md. Offline experiments below use the same cache and `local_files_only=true`.

## 7. Run real smoke tests and all tests

```sh
python -m vocabulary_ranking smoke-test-models --image data/cafe.jpg \
  --cache-dir "$VOCABULARY_MODEL_CACHE" --device cpu \
  --output .cache/models/smoke-result.json
export YOLO_SMOKE_MODEL="$VOCABULARY_MODEL_CACHE/yolo/v8.3.0/yolo11n.pt"
export BLIP_SMOKE_MODEL="$VOCABULARY_MODEL_CACHE/huggingface/models--Salesforce--blip-image-captioning-base/snapshots/82a37760796d32b1411fe092ab5d4e227313294b"
export CLIP_SMOKE_MODEL="$VOCABULARY_MODEL_CACHE/huggingface/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
export REAL_MODEL_SMOKE_IMAGE="$PWD/data/cafe.jpg"
python -m pytest -q
```

These variables enable all four real integration tests. Smoke inference is not scientific performance evaluation.

## 8. Create or validate/reuse the 80/20 split

Preparation already created it at physical-image level. This command reuses and validates that manifest rather than creating a fresh random split:

```sh
python - <<'PY'
from vocabulary_ranking.datasets import load_dataset, prepare_experiment_data
x = prepare_experiment_data(load_dataset('data/dataset_a.json'),
    load_dataset('data/dataset_b.json'), 'data/splits/dataset_a_split.json',
    seed=42, development_fraction=0.8, stratify=True)
a, b = x.dataset_a.development, x.dataset_a.internal_test
assert {s.group_id for s in a.samples}.isdisjoint(s.group_id for s in b.samples)
assert len({s.group_id for s in a.samples}) == 4000
assert len({s.group_id for s in b.samples}) == 1000
assert len({s.group_id for s in x.cross_domain_test.samples}) == 2000
print('Validated: 4000 development / 1000 internal / 2000 external images')
PY
```

Validation/stratification may read annotation and file metadata before freeze. Internal **metrics and inference results** must not be used for tuning. Do not revise the reference rule or lexical filtering after inspecting test outcomes.

## 9–15. Execute the one-way master protocol

These steps share **one existing master command**, rather than fifteen independent invocations that could accidentally refit configuration. Inspect `configs/experiment.real.json` before starting: it has explicit pinned models, cache-only loading, A2/B1/B2, seed=42, K=5, declared threshold/lambda/prompt candidates and seeded weight search. Output directory is `results/scientific-coco-sun-v1`; use an explicit new output directory for a genuinely new development study. Final evaluation is expensive on CPU.

```sh
python scripts/run_full_experiment.py --config configs/experiment.real.json
```

The implemented order is:

9. **Development-only tuning:** evaluate declared hyperparameter/threshold candidates on A development; fit min-max on development if configured. Optimize final weights over precomputed matrices with seeded simplex search. Default identity needs no fitted ranges. Default CV folds=1 is development resubstitution, not held-out validation; image-grouped development CV is available in the weight optimizer.
10. **Freeze:** after development ablation, save tuning/final_frozen_config.json and final_config.json. This is the no-tuning boundary. Restarting tuning in the frozen study directory fails.
11. **Internal evaluation:** evaluate A/internal_test with the frozen configuration.
12. **Cross-domain evaluation:** evaluate B with the **same** frozen configuration; no fit or parameter selection is called.
13. **Baselines:** internal/external evaluation each compares visual, semantic, CEFR, educational and proposed on the exact same per-sample criterion matrix/candidate set. They are evaluated together in steps 11/12, not by rerunning independent candidate generators.
14. **Ablation:** M1, M2, M3, M4, Proposed; disabled weights zero, active weights renormalized. Development ablation occurs before freeze; internal/cross-domain ablation follows final evaluations and cannot select new parameters.
15. **Outputs/report:** save per-sample/per-image metrics, means/std, CIs/paired comparisons, final CSVs, immutable config and metadata, and final/report.md with only computed numbers. Reports separate in-domain and cross-domain results.

Verify final hashes and output files after successful completion:

```sh
python - <<'PY'
from pathlib import Path
import json
root = Path('results/scientific-coco-sun-v1')
i = json.loads((root/'internal_test/metadata.json').read_text())
b = json.loads((root/'cross_domain_test/metadata.json').read_text())
assert i['configuration_hash'] == b['configuration_hash']
print('Same frozen hash:', i['configuration_hash'])
for name in ('internal_test.csv','cross_domain_test.csv','baselines.csv',
             'ablation.csv','config.json','metadata.json','report.md'):
    assert (root/'final'/name).is_file(), name
print('All final artifacts present')
PY
```

Final metric CSVs include P@5, Recall@5, F1@5, NDCG@5 and MAP, std, counts and bootstrap CIs. MAP is mean full-ranking AP, **not AP@5**. Scenario folders also contain per_sample.csv, per_image.csv, paired_comparisons.csv and reference_scope_summary.csv. Do not claim proposed superiority without appropriate observed evidence and the reference/CI limitations documented in FINAL_AUDIT.md.

## Recovering the interrupted scientific run (2026-10-10)

Five decodable SUN397 images had `.jpg` names but PNG/GIF encodings. The local
copies were losslessly repaired; all 7,000 physical images now pass the runtime
loader's strict checks. Dataset A, split, references and frozen scientific
configuration are unchanged. The scientific experiment remains incomplete.

The saved internal evaluation and development ablation can be reused; the old
cross-domain inference was not checkpointed. Use explicit frozen resume:

```bash
HF_HUB_OFFLINE=1 VOCABULARY_MODEL_CACHE="$PWD/.cache/models" \
  .venv/bin/python scripts/run_full_experiment.py \
  --config configs/experiment.real.json --resume \
  >> results/scientific-coco-sun-v1-resume.log 2>&1
```

This command has **not** been run during diagnosis. It does not retune. It computes
missing cross-domain matrices, reuses them for cross-domain ablation, and computes
missing internal-test ablation matrices. Atomic per-sample checkpoints protect
future interruptions; mismatched configuration/dataset/model/split/seed/code or
preprocessing provenance is rejected. See [FAILURE_RECOVERY.md](FAILURE_RECOVERY.md)
for exact offending paths, retained state, audit artifacts and resume safeguards.

## v2 blind-holdout boundary

The exposed v1 COCO internal test and SUN397 dataset are not new independent v2 tests. The new train2017 holdout is created and sealed with:

```bash
.venv/bin/python -u scripts/prepare_final_holdout.py --seed 42 --workers 8
.venv/bin/python scripts/prepare_final_holdout.py --verify
```

Creation refuses to overwrite an existing holdout. Use only the original COCO **development** partition for v2 selection. No development/tuning/CV or model-selection operation may use the sealed holdout. See [FINAL_HOLDOUT_V2.md](FINAL_HOLDOUT_V2.md) for the deterministic selection, independent reference rules, integrity checks and restrictions. This preparation command performs no model inference or final metric calculation.

## Final v2 method is frozen — verification only

The selected final architecture is **v1 candidate generation / v2 structured
Context / five criteria / K=5**. WordNet candidate expansion is disabled. The
fixed method is `configs/experiment.v2.final.json`; its freeze record and complete
development results are under
`results/scientific-coco-v2-development/final_freeze/`.

Verify the frozen method without reading the sealed holdout:

```bash
.venv-v2/bin/python scripts/verify_v2_final.py \
  --expected-sha256 040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041
```

This is not an evaluation command. The supplied sealed manifest hash remains
`e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115`;
the holdout has not been opened or evaluated. Do not rerun development tuning,
holdout preparation, or legacy `run_full_experiment.py` with this versioned JSON.
An explicitly authorized future evaluator must use the verified frozen method,
including the legacy context view for v1 candidates and v2 Context for C_ctx.
After final evaluation, report the results without changing the method. See
[V2_TUNING.md](V2_TUNING.md) and the generated `FREEZE_REPORT.md` for the exact
selection procedure, zero Educational/Context weights and reproducibility limits.
# One-time frozen v2 final blind evaluation

The authorized confirmatory evaluation has a dedicated entry point. It verifies
the exact frozen method before reading the sealed holdout, then verifies all
2,000 physical image hashes and 6,000 A2/B1/B2 samples. It never invokes tuning.
It preserves the original v1 candidate context view and uses the frozen v2
context view for criterion evaluation. All five criteria are computed; the
frozen Educational and Context aggregation weights remain zero.

```bash
# Run once; do not start another concurrent evaluator.
.venv-v2/bin/python -u scripts/evaluate_v2_final.py

# Only after an interruption: continue exactly the same bound evaluation.
.venv-v2/bin/python -u scripts/evaluate_v2_final.py --resume

# After successful completion: independently reconstruct saved metrics,
# verify all CSVs and protected artifacts, without model inference.
.venv-v2/bin/python scripts/evaluate_v2_final.py --verify-results
```

Outputs: `results/scientific-coco-v2-final-holdout/`. Atomic per-image/stage
checkpoints contain objects, captions and all five criterion breakdowns for
each target level. A crash within an unpublished stage may repeat that stage;
completed stages and complete physical-image units are reused. Resume rejects
changed method, manifest, evaluator, resources, datasets, seeds or preprocessing.
`COMPLETE.json` is published only after report generation and final integrity
checks; its presence prohibits another inference run. `evaluation_state.json`
records progress and `evaluation_metadata.json` records the successful run.
The existence of checkpoints alone is not a claim of a completed experiment.

The four existing pure baselines share the same evidence and candidate sets.
M1–M5 use frozen prefix-restricted, renormalized weights; therefore M3, M4 and M5
are identical with the selected zero weights. Context-only is not registered
in the existing baseline protocol and is omitted. Metrics use K=5 and full-ranking
MAP. Bootstrap intervals cluster A2/B1/B2 by physical image, with the frozen
2,000 resamples and seed 42. Paired comparisons include ordinary and simultaneous
four-baseline intervals. Final results never authorize parameter modification.
