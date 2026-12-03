# Reproducible SUN397 acquisition

The original dataset remains **SUN397, Princeton University**. Dataset A remains
MS COCO 2017 validation. Dataset B remains evaluation-only, with seed=42 by
default, 100 scene categories and 20 images/category. No replacement dataset,
tuning using B, or changed category sampler is introduced.

## Source inspection and selective retrieval

The community mirror [zhengli97/SUN397_Dataset](https://huggingface.co/zhengli97/SUN397_Dataset/tree/99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a)
is a **model-type Hugging Face repository**, despite its dataset contents.
The pinned tree inspected during implementation lists README.md, .gitattributes,
Partitions.zip and SUN397.tar.gz; there are no individual image objects or a
seekable per-image archive index. The original fixed-seed selection needs the
complete sorted source image population. A monolithic gzip tar cannot provide
selective image retrieval with this protocol from the exposed repository files.

Therefore **the full archive must be downloaded**. The project now manages this
automatically; the user does not need to manually download, fully extract or
organize it. The unrelated Partitions.zip is not downloaded or used. The mirror
is a pinned community redistribution, not an official Princeton-hosted endpoint.
The recorded hash certifies the mirror bytes, not an independently downloaded
Princeton archive comparison.

Pinned metadata obtained through the Hugging Face model/tree API:

- repository: zhengli97/SUN397_Dataset; repo_type=model
- revision: 99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a
- filename: SUN397.tar.gz
- exact size: 39,077,296,924 bytes (39.077 GB decimal)
- published LFS SHA-256: f404130965a7ad77bed5ececc71e720ab50f3cc1e1bb257257610d38f3b928ec
- URL: https://huggingface.co/zhengli97/SUN397_Dataset/resolve/99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a/SUN397.tar.gz
- original source: https://vision.princeton.edu/projects/2010/SUN/

## Command

```sh
python -m pip install -e '.[datasets]'
python -m vocabulary_ranking download-sun397 \
  --output-dir data/SUN397_subset --cache-dir .cache/datasets \
  --seed 42 --categories 100 --per-category 20 \
  --coco-val2017 /absolute/path/to/coco/val2017 --delete-archive
```

Existing inference environments already include the required pinned
huggingface-hub dependency. Use --dataset-a with a prepared Dataset A JSON instead
of --coco-val2017 if available. Without either, acquisition explicitly records
A/B overlap as not_checked; combined preparation still enforces the overlap guard
before publication/evaluation. The raw COCO check hashes available files; complete
5,000-image/count/annotation validation belongs to the existing combined builder.

The Hub downloader caches/resumes partial transfers in the dedicated cache
`.cache/datasets/sun397/<revision>/`. Network failures retain partial/cache data;
checksum or selection failures retain the archive. --offline uses local files
only, and a valid completed compact subset can be reused after archive deletion.
Do not expect an uncached offline first run to download anything. If global
HF_HUB_OFFLINE is set, unset it deliberately for the initial online download.
No HF_ENDPOINT override or alternate dataset is selected automatically.

## Extraction and compatibility

Two sequential local decompression passes are necessary: the first reads the
archive directory/class metadata and indexes the full original paths, the second
writes only selected images. This avoids a full extraction but does **not** avoid
the complete network payload or local scan time. Allow space for the archive
plus the compact images during preparation; both scans can take considerable
time. The implementation never downloads 39GB during normal tests.

The sampler is shared with the existing full-tree SUN builder and retains its
exact ordering/RNG logic: sorted full class list, Random(seed).sample categories,
sorted chosen categories, sorted pathlib image pools, sample images with the same
RNG, then sort selected paths. It does not substitute another category when one
has insufficient images. Unsafe tar paths, links used as images, missing/duplicate
class files or members, corrupt selected images, duplicate image hashes and
known A/B overlaps fail before the staged directory is published.

Result:

```text
data/SUN397_subset/
    ClassName.txt          # entire original list; do not trim to 100 classes
    subset_manifest.json   # selection, source, archive checksum, image hashes
    a/.../*.jpg            # original category-relative paths, selected images only
    ...
```

The manifest seals seed/category/image settings and verifies every file/hash,
category, class list and image population on reuse. This prevents accidentally
re-sampling a compact tree with a different seed or file count. All selected
classes contain exactly 20 images at defaults; exactly 2,000 distinct file hashes
are required. Category labels and relative paths are preserved.

```sh
python scripts/prepare_image_datasets.py \
  --coco-val2017 /absolute/path/to/coco/val2017 \
  --coco-annotations /absolute/path/to/annotations_trainval2017/annotations \
  --sun397 data/SUN397_subset --seed 42 --output-dir data
```

This existing builder produces canonical dataset_a.json/dataset_b.json and the
image-level 80/20 A manifest; SUN expands to A2/B1/B2 only after its 2,000 physical
images are selected. Mirror/revision/archive checksum/selection manifest provenance
is retained in Dataset B source metadata and independent reference annotations.
No downloaded annotation is sent to an optimizer. Existing external_test /
cross_domain_test tuning guards remain active.

## Cleanup and provenance

--delete-archive deletes only the dedicated cached SUN397.tar.gz after successful
compact validation (and overlap checking when A was supplied). It does not delete
shared Hub blobs, caller-owned directories or a full extraction. No full extraction
is created. After deletion, another selection/output requiring different images
needs another archive download. Selection manifest records original source,
mirror/repository/type/revision/URL, archive size/hash, seed, selected categories,
selected paths/sizes/SHA-256, role/split, original population counts, Python version
and preprocessing timestamp. Completed selection reuse is validated, not silently
rewritten. Cached tar archives and default compact output are ignored by Git.

## Verification status

Selection/download/extraction/cleanup logic is unit tested using tiny generated
archives and mocked downloads. A synthetic 105-category population verifies the
actual default 100 × 20 output and 2,000 unique hashes. Full-tree parity,
determinism, source pinning, checksum failure, unsafe paths, altered images,
COCO overlap, insufficient categories and evaluation-only guards are covered.
The complete suite passed on 2026-10-07: **705 tests passed**, including the
available opt-in real-model integration tests. `pip check` found no broken
requirements and `git diff --check` passed.
**The real 39GB archive was not downloaded and no real SUN subset was prepared**
during implementation. End-to-end processing of that real archive remains to be
performed using the command above.
