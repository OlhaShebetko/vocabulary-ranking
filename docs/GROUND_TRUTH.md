# Independent evaluation references and statistical reporting

## Prediction is not ground truth

`RankedWord` and the proposed pipeline output are **predictions**. Neither their
order, scores, YOLO objects, BLIP captions nor CLIP embeddings construct reference
labels. `datasets/ground_truth.py` imports only annotation/data/lexical utilities;
it has no vision, captioning, semantic-scoring or ranker dependency.

Canonical sample fields are `reference_vocabulary` (positive-relevance words,
sorted by grade then alphabetically), `reference_relevance` (including explicitly
judged zeros), and `ground_truth` (source/rules/provenance metadata). Old
`expert_ranking`/`relevance` inputs/read aliases remain for compatibility; new
serialization never calls automatic references expert rankings. Files containing
both legacy and canonical aliases are rejected as ambiguous.

## COCO: scalable independent automatic reference-v1

Input evidence: official object category labels from instances_val2017.json and
all official **human-written** captions from captions_val2017.json. The object
annotations and captions are not inferred from the proposed models and are not
fed into inference. The same EnglishLexicalNormalizer as candidate generation is
used. Whole single-word category units are accepted for direct object evidence;
multiword category components are not assigned direct-object status. Caption
normalization can independently supply their component words.

For lemma w, image I and target L define:

- O(w,I)=1 when a single-word official category normalizes to w, otherwise 0.
- H(w,I)=number of human captions containing w / number of human captions.
  Repeated tokens count only once per caption.
- d=abs(ordinal(EFLLex-derived CEFR(w))-ordinal(L)).
- T(w,L)=max(0,1-d/2): same level=1, adjacent=.5, distance≥2=0.
- **reference_relevance(w,I,L)=(2*O(w,I)+H(w,I))*T(w,L)**, in [0,3].

Words without CEFR annotations or lexical-statistics coverage are excluded, with
counts recorded. Frequency magnitudes do not affect the reference grade. This
fixed exposure-compatibility rule is versioned and chosen independently of
predictions/test metrics: no reference weight/threshold tuning is performed.
References include all positive words, not only predicted candidates, so missed
reference items lower Recall/AP/NDCG. Explicit zero grades remain available.

This is an **annotation-derived relevance proxy**, not expert CEFR-conditioned
pedagogical judgment. It reuses the external EFLLex resource available to the
method; CEFR correctness against this proxy is not an independent validation of
EFLLex itself. COCO-trained detector performance on val2017 is in-domain, not
unseen-corpus validation. Human captions are incomplete descriptions; absent
words are unjudged (metrics currently treat them as zero), not proven irrelevant.

Vocabulary evidence is normalized once per image/annotation payload and reused
for A2/B1/B2 variants. No per-image LLM or model inference is required. Resource
hashes and mapping version are in ground_truth metadata; source annotations and
reference provenance participate in dataset fingerprints.

## SUN: supported claims and controlled human subset

Automatic SUN references use **official scene labels only**. Class path tokens
(e.g. `/a/airport_terminal`) are normalized and lexical-resource filtered.
For label tokens O=0,H=1, with the same fixed CEFR compatibility T. The scope is
`sun_scene_label_only`: metrics support scene-label lexical retrieval, **not**
rich object/action vocabulary quality or general learning effectiveness. There
is no BLIP-generated ground truth.

For richer evaluation, import independently collected human ratings:

```csv
image_id,target_level,candidate_word,relevance_score,annotator_id
sun397_<group-id>,A2,terminal,3,annotator_1
sun397_<group-id>,A2,terminal,2,annotator_2
```

`image_id` is dataset group_id (fallback sample_id), and level must match an
existing sample. Ratings are finite [0,3]. Each annotator must judge the same
explicit word panel for each image/level. Duplicated annotator/item entries,
foreign IDs/levels, missing values and malformed candidates fail. Missing ratings
are not zero-imputed. Reference grades are arithmetic means across annotators.
Individual ratings, annotator IDs, the judged panel and input hash are retained.

Report agreement for each annotator pair over jointly rated items: exact
agreement, mean absolute difference and quadratic-weighted Cohen kappa for integer
0..3 ratings. kappa=1-D_observed/D_expected, disagreement weight=(a-b)^2/9.
Constant marginals or noninteger ratings give null kappa, never fabricated 1.
Agreement is descriptive, not proof of annotation validity. With one annotator
there is no pairwise agreement statistic.

Use a balanced independently defined word pool; blindly rating only Proposed's
TOP-K induces pool bias. Results on a controlled human subset cannot be claimed
for all SUN397. Human reference files are evaluated separately; mixed sources
are labeled in outputs and additionally summarized by reference scope.

## Commands and migration

COCO/SUN preparation now creates automatic references from independent
annotations using local `data/cefr.csv` and `data/lexical_statistics.csv`:

```bash
.venv/bin/python scripts/prepare_image_datasets.py \
  --coco-val2017 /datasets/coco/val2017 \
  --coco-annotations /datasets/coco/annotations \
  --sun397 /datasets/SUN397 --output-dir data/prepared-reference-v1
```

For existing prepared annotation-only files:

```bash
.venv/bin/python scripts/prepare_ground_truth.py \
  --dataset data/dataset_a.json --output data/dataset_a_reference_v1.json

.venv/bin/python scripts/prepare_ground_truth.py \
  --dataset data/dataset_b.json --human-judgments annotations/sun_human.csv \
  --human-only --output data/sun_human_validation.json
```

The human-only option retains only independently human-judged image/levels;
other samples are never promoted to human validation. An adjacent
`.agreement.json` contains annotator agreement. Scripts reject in-place overwrite.
Point the experiment config at new datasets and an explicit new manifest: changed
annotations invalidate old fingerprints. Image-group split integrity and seed
remain unchanged. Do not reoptimize or select parameters based on new test results;
finish/reference-version the design before the final evaluation.

This section supersedes earlier annotation-pending documentation for these
builders. Unknown/manual-unannotated datasets can still be pending and remain
blocked by readiness guards. Real image datasets have not been supplied locally;
no real scientific results are generated by this change.

## Metrics and uncertainty

Primary ExperimentRunner outputs contain per-image/level Precision@K, Recall@K,
F1@K, NDCG@K and full-ranking AP. MAP=mean AP. Aggregates report mean, population
std (ddof=0), sample count, unique-image count and percentile bootstrap 95% CIs.

The resampling unit is the **physical image**: all A2/B1/B2 observations move
together. Defaults: 1,000 bootstrap draws, frozen experiment seed. Bootstrapped
aggregate means preserve image-level sample counts. `per_image.csv` also reports
mean metrics across levels per image/method. Empty groups yield null aggregate
values; one-image CIs collapse and are not meaningful uncertainty estimates.

`paired_comparisons.csv` compares Proposed with each baseline using matching
image/level samples. It reports equal-image-weighted mean paired deltas, paired
image-cluster bootstrap 95% intervals and two-sided sign-flip p-values. Exact
sign enumeration for ≤10 images; seeded Monte Carlo otherwise (plus-one
correction). Fewer than two images give null p-values. Bonferroni adjustment
covers all reported baseline×metric comparisons. No automatic superiority claim
or tuning follows these outputs.

Assumptions: independent image clusters and an exchangeable/symmetric paired
null. Scene/category dependence and multiple related images can invalidate those
assumptions; intervals are not a substitute for dataset independence review.
Percentile bootstrap is a practical approximation, not an exact finite-sample
coverage guarantee. Scope-specific summary files prevent silently treating
scene-only and human-rated references as the same scientific target.

For larger studies set `bootstrap_resamples` explicitly when constructing
ExperimentRunner; the choice/seed is recorded and must be declared before viewing
test results. Existing tuning guards continue to reject internal_test and all
SUN cross-domain samples. The model configuration is never changed by statistics.
