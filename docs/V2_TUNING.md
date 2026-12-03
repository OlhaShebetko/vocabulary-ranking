# Development-only v2 selection

Run from the repository root in the isolated v2 environment:

```bash
.venv-v2/bin/python -m pytest -q -m 'not integration'
.venv-v2/bin/python scripts/tune_v2_development.py \
  --config configs/experiment.v2.tuning.json
```

This command reads only approved original COCO development records/images and
their completed development evidence. It never loads or encodes a YOLO, BLIP or
CLIP model. Incompatible source/model-weight/NLP/preprocessing/code/image hashes
are rejected. Requested text scores absent from the cache are rejected, without
an automatic inference fallback. Original internal-test records in the shared
Dataset A envelope are discarded before reference-field access/image validation.
No SUN or blind-holdout file is opened.

## Predeclared protocol

- Five outer image-group folds, seed 42: 3,200 training and 800 validation images
  each; 9,600 and 2,400 target-level samples. Image hashes and all CEFR variants
  stay grouped. The persisted manifest also records each inner split.
- Each outer training fold contains an inner 2,560-image weight-fitting split
  and 640-image parameter-selection split. Only inner NDCG@5 selects one of the
  three ordered grid settings: one accepted expansion, three synonyms without
  hypernyms, or the original three-expansion rule with immediate hypernyms.
  All other candidate/context parameters are fixed, not secretly searched.
- Weight search uses seeds 42–46, 128 draws per seed plus eight anchors
  (equal/expert/v1 and five vertices). Half the draws use the full simplex;
  half choose a nonempty support mask uniformly and draw Dirichlet(1) there.
  Every criterion may receive exactly zero. Primary-score ties prefer the
  earlier trial; secondary metrics never select anything.
- Refit weights on the entire 3,200-image outer training fold, then predict its
  untouched 800-image validation fold. The outer validation fold selects no
  parameter or optimization seed. Each image receives one out-of-fold prediction.
- Identity normalization is fixed. No normalization parameters or thresholds
  are fitted. Frequency scaling uses the fixed public lexical-resource maximum,
  not evaluation images or their candidate batches.
- The final parameter is the modal **inner-selection** choice, with grid order
  breaking vote ties. Final weights are fitted on all development for that
  parameter. That training objective is labelled training, never CV performance.

## Controls and interpretation

Pure Visual/Semantic/CEFR/Educational/Context baselines use alphabetical ties.
Weighted Proposed and nested M1–M4 preserve the existing semantic secondary tie
rule. In particular, M1 has R=C_vis but Semantic can decide its exact ties; it
can therefore differ from the pure Visual baseline. The same caveat applies to
any unit-vector weighted model. No original ranker is modified.

Nested ablations zero inactive weights and renormalize each fold's selected
Proposed weights. A zero active mass uses equal active weights, fixed in advance.
They measure removal from the fitted model, not independently optimized ablated
optima. Architecture controls keep weights fixed: replace only candidates with
v1 candidates, or retain v2 candidates and restore the v1 Context extractor and
matcher. A separate control restores the old v1 weights on the v2 representation.

Report macro P@5/R@5/F1@5/NDCG@5 and full-available-ranking MAP, plus fold SD.
Bootstrap 2,000 physical-image clusters, preserving all three levels together.
Paired differences resample image-level deltas. Report ordinary 95% intervals
and simultaneous Bonferroni intervals over the 12 primary NDCG comparisons.
The strongest comparator is a descriptive selection, not a parameter-selection
input. Secondary intervals are descriptive and do not control a larger testing
family. Conditional bootstrap treats fitted CV models as fixed; it does not
capture all uncertainty from overlapping training folds/model selection.

Errors are relative to independent, non-exhaustive reference labels. Unjudged
predictions are not expert-confirmed incorrect words. Conditional TN uses only
candidate ∪ positive-reference vocabulary. FP provenance classes overlap in
evidence; their exclusive taxonomy labels use a documented priority and do not
prove causes. Examples never update a dictionary or rule.

## Checkpoints, outputs and freeze boundary

New outputs live in `results/scientific-coco-v2-development/tuning/`. Per-image
criterion reconstruction and per-search completed objectives use atomic writes
and compatible hash bindings. An interrupted identical command reuses them.
Incomplete files are never completion markers; changed bindings fail closed.
Completed reports and frozen candidates cannot be overwritten by the command.

## Development root-cause diagnostic

```bash
.venv-v2/bin/python scripts/analyze_v2_root_cause.py --allow-development-references
```

This reads existing development evidence and out-of-fold predictions. The flag
permits guarded access to the original development reference labels, which are
absent from the cached score matrices; internal-test records are excluded before
reference/image validation. It performs no inference, search, fitting or freeze.
Outputs are separate in `results/scientific-coco-v2-development/root_cause/`;
completed diagnostic output cannot be overwritten automatically.

The completed diagnostic found 554 samples improved, 3,083 worsened and 8,363
unchanged. Newly introduced WordNet candidates produced 617 reference-positive
and 13,964 nonpositive/unjudged Top-5 entries. The actual selected one-expansion
pool had 23.93% reference coverage and 9.08 candidates per image, distinct from
the earlier three-expansion architecture diagnostics. Shared-word rank losses
outweighed added-positive gains. See `ROOT_CAUSE_REPORT.md` for A–Q findings,
source overlap accounting, paired intervals, score margins and limitations.
The joint v1-candidate/v1-Context architecture was not evaluated; this diagnostic
does not create a frozen configuration or authorize blind evaluation.

The predeclared freeze rule requires at least three agreeing inner choices,
a positive simultaneous paired NDCG interval against the strongest pure baseline,
and no significant superiority of the strongest ablation over Proposed. If it
fails, only a provisional selected candidate is saved; no frozen config is emitted.
If it passes, `configs/experiment.v2.frozen.json` contains the complete immutable
candidate snapshot and canonical configuration hash. Its `.sha256` sidecar records
the SHA-256 of the actual JSON file, a distinct checksum. Loading verifies both.

**Freezing does not authorize final holdout evaluation.** No final evaluation
command is part of this task. Original v1 and previous v2-development artifacts
remain preserved. See the generated `V2_TUNING_REPORT.md` for actual results and
the complete A–Y findings; these are development validation, not a scientific
holdout result.

## Completed development run

The completed run selected the one-expansion setting in all five inner selections.
Proposed NDCG@5 was 0.396214, versus 0.324989 for the strongest pure baseline
(Visual) and 0.412234 for the v1-candidate architecture control. The predeclared
freeze rule therefore failed: no `experiment.v2.frozen.json` was created.
`selected_candidate.json` is provisional and cannot be loaded as frozen.
Do not rerun the completed command to overwrite these results or evaluate the
blind holdout. Exact executed source snapshots, fold/checkpoint integrity checks,
all result tables and five figures are preserved in the tuning directory.

## Final fixed-architecture weight freeze

The subsequent authorized weight-only procedure fixed **v1 candidate generation +
v2 Context + all five criteria, K=5** before searching. It used the same grouped
folds and cached evidence, with inner validation selecting optimization seeds and
outer validation reporting performance. It did not reopen architecture selection.

The completed run froze `configs/experiment.v2.final.json` with exact file SHA-256:

`040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041`

Selected weights: Visual 0.1812244759472397, Semantic 0.1272227096219571,
CEFR 0.6915528144308032, Educational 0, Context 0. Both zero-weight criteria remain
specified/computed; the effective frozen weighted sum uses the other three.
OOF NDCG@5 is 0.424394484, image-cluster 95% CI [0.417087763, 0.431920922].
These are development estimates conditional on earlier architecture selection,
not blind-test results. The earlier expanded-pool freeze remained unsupported.

Freeze output/report: `results/scientific-coco-v2-development/final_freeze/`.
The original command was:

```bash
.venv-v2/bin/python scripts/freeze_v2_final.py --config configs/experiment.v2.final-selection.json
```

It now refuses further tuning/overwrite because the final method is frozen.
To verify it without opening the holdout:

```bash
.venv-v2/bin/python scripts/verify_v2_final.py \
  --expected-sha256 040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041
```

The `.sha256` file is a JSON checksum record, not a `sha256sum -c` text file.
Verification checks exact config bytes, its canonical hash, freeze record, bound
source/model/lexical/NLP resources and recorded dependency versions. Future final
evaluation must perform these checks before holdout I/O or inference and implement
the declared two context views. The generic legacy experiment CLI is not the
versioned final-architecture evaluator. No holdout evaluation ran here, and no
weights, thresholds, candidates, Context, normalization or model choices may be
changed based on future final-holdout results.
