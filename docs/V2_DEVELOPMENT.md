# Opt-in v2 development method

v1 generators, caption rules, scorers, default pipeline and frozen experimental artifacts are retained. v2 lives exclusively in `src/vocabulary_ranking/v2/`. The original Dataset A **development** image groups are the only permitted real inputs. Original internal test, SUN397 and the sealed final holdout are forbidden for debugging, selection, diagnostic inference and evaluation.

## What changes

v1 already includes every normalized BLIP-caption word, detected label and structured concept. Its coverage bottleneck is therefore not the absence of a caption-token loop: one short generated caption covers less vocabulary than five independent human captions. It also uses simplemma without sentence POS, a tiny inventory of six scene patterns/nine actions/six colors, and no role rules.

v2 uses the fixed local `en_core_web_sm==3.8.0` pipeline with spaCy 3.8.11 to derive POS-aware lemmas and dependency categories. Affirmative verbs populate actions, adjectival modifiers/predicates populate attributes, caption nouns populate related concepts, and explicit noun scenes/roles use WordNet ontology ancestors. Detector labels remain detector evidence; they do not populate scene/action/role/attribute fields. Role nouns require a worker/professional/leader/student/athlete/relative ancestor; activities never imply occupations. All derived caption facts remain one producing origin for source-diversity scoring.

Candidate generation preserves the **image-derived v1 candidates as its resource-compatible base**, then adds resource-supported POS-aware words and bounded WordNet expansions. This preserves legacy lexical-resource forms instead of silently replacing a gerund/ambiguous form with a different resource key. No reference word is inserted. A 128-image development pilot exposed reduced reference coverage when the initial implementation replaced those forms; its outputs remain separate as development-only implementation history. No held-out observation or handcrafted FP/FN dictionary informed this correction.

New additions must have actual existing CEFR and frequency lookups. Original base words retain the existing explicit unknown-data policies. Single words are lowercase and deduplicated by resource key. Legacy/canonical forms may represent overlapping lexical senses; this remains a limitation of retaining the fixed v1 resources/references. No lexical dataset, reference label or frequency value is rewritten.

Princeton WordNet 3.0 supplies synonyms from one POS-matched first synset and one immediate hypernym (excluding `noun.Tops`). There are at most three accepted expansions per unique word/POS anchor, regardless of how many channels mention that anchor, and 64 total candidates. Original base evidence precedes additions. Multiword detector labels use their complete lexical phrase for expansion rather than separately expanding their component nouns; multiword expansion forms are kept as metadata. First-sense expansion is a hypothesis, not word-sense disambiguation or a new direct detector class. Provenance records source word, sources, synset and relation.

The five criterion formulas, normalization, models, thresholds and development-selected v1 ranking weights are retained. Context/Visual matching in the opt-in v2 pipeline uses the same POS-aware normalizer as v2 structured extraction. The Context ranking weight is not increased. Additional independent predictive/educational value is not established merely by populating more fields.

## Versioned resources

- spaCy 3.8.11; `en_core_web_sm` 3.8.0, official release wheel.
- NLTK 3.9.2; WordNet 3.0 archive from `nltk/nltk_data` commit `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`.
- WordNet archive SHA-256: `cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59`.
- ijson 3.4.0.post0 for development membership filtering before sample validation.

No inference-time download or alternate-corpus fallback occurs. NLP model files, WordNet source/hash, pinned YOLO/BLIP/CLIP weights/revisions, runtime package versions, source/split/resource hashes and implementation hashes are recorded in development output bindings.

Official documentation: [spaCy English pipeline](https://spacy.io/models/en/), [NLTK WordNet APIs](https://www.nltk.org/howto/wordnet.html).

## Install separately from v1

Use a separate environment; do not upgrade the v1 environment in place. The environment used here is `.venv-v2/`, with the existing inference environment available through a local `.pth` file and separate NLP dependencies. It is ignored by Git. For a standalone installation on the same macOS ARM/Python 3.14 platform:

```bash
python3.14 -m venv .venv-v2
.venv-v2/bin/python -m pip install -r requirements/inference-macos-arm64-py314.lock.txt
.venv-v2/bin/python -m pip install -e '.[dev,diagnostics,v2]'
.venv-v2/bin/python -m pip install --no-deps \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

On another platform, install the documented compatible CPU/CUDA inference dependencies rather than using the macOS lock. Preserve exact model revisions and record that environment. Prepare the pinned WordNet resource (no image dataset access):

```bash
.venv-v2/bin/python scripts/prepare_v2_nlp.py
.venv-v2/bin/python scripts/prepare_v2_nlp.py --verify
```

This checks the exact archive SHA above. It is a lexical resource, not COCO-derived labels. `requirements/v2-nlp.txt` pins the NLP packages/model URL, and `requirements/v2-macos-arm64-py314.lock.txt` records the installed environment.

## Development comparison

```bash
.venv-v2/bin/python scripts/compare_v2_development.py \
  --config configs/experiment.v2.development.json
.venv-v2/bin/python -m pytest -q -m 'not integration'
```

The supplied configuration uses all 4,000 original development physical groups, expanded to 12,000 A2/B1/B2 coverage records. References enter only the downstream coverage counter, never either generator/extractor. The loader parses the Dataset A envelope and split membership, discarding internal records before reference access/image validation. No held-out results CSV or cache is scanned.

YOLO and BLIP run once per development physical image. CLIP encodes the image once and batches the union of v1/v2 candidate texts. These are criterion diagnostics, not a ranking experiment. Atomic evidence checkpoints persist objects/caption and completed semantic scores. Model/source/image/version mismatch fails closed. Prior evidence import accepts only development-bound checkpoints with identical source/split/development membership, model provenance and image-model configuration; only raw objects/captions are reused after a candidate-rule change, with semantic scores recomputed for the new union.

CPU collection can be split into disjoint approved groups with a fixed two-thread budget per process:

```bash
.venv-v2/bin/python scripts/compare_v2_development.py --worker-index 0 --workers 2
.venv-v2/bin/python scripts/compare_v2_development.py --worker-index 1 --workers 2
# After both workers finish, merge all completed evidence and produce diagnostics:
.venv-v2/bin/python scripts/compare_v2_development.py
```

Run the workers in separate terminals. They publish identical binding metadata and atomic per-image checkpoints, with no final report writer race. The final command reuses the completed evidence; it does not repeat model inference. CPU thread count is recorded in the binding and shared between workers.

A completed diagnostic directory is not overwritten. Interrupted identical runs reuse its completed checkpoints. To reproduce a completed analysis, choose a new development output directory in a copied config. Never point outputs or evidence imports at protected v1/holdout directories. This task performs no weight optimization, final configuration selection, baselines, ablations or final holdout evaluation.

The supplied `evidence_sources` entries refer to interrupted development-only runs from this implementation session. On a fresh checkout without those caches, explicitly remove that optional list from the copied configuration to collect fresh evidence. A requested but missing or incompatible cache is rejected rather than silently replaced.

After the completed comparison, a matched-pool diagnostic can reuse its evidence without loading any vision model:

```bash
.venv-v2/bin/python scripts/compare_v2_common_context.py \
  --config configs/experiment.v2.development.json
```

This produces `context_common_candidate_comparison.csv` and `.json` on the same image/word pairs present in both versions. It accepts only the approved development partition and verifies the cache, resource and implementation bindings. No reference relevance is used in that calculation.

## Interpretation

Coverage is a candidate-set diagnostic, not achieved Recall@5 of a ranked method. Empty reference sets contribute zero to macro coverage/ceiling; micro reference coverage aggregates positive-item counts. The main Context correlations use each version's own candidate pool, so pool composition is a confound; the separate matched-pool file addresses that comparison limitation. Neither analysis establishes independent educational usefulness or unique predictive contribution. Per-source memberships overlap and must not be interpreted as independent channels. A richer extractor can still hallucinate through its BLIP input, select the wrong lexical sense, or add generic expansions. Future parameter selection must remain development-only; the exposed original tests cannot be recycled as independent v2 final tests.
