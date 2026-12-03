"""Persisted, deterministic Dataset A splits and independent external Dataset B."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import floor, isfinite
from pathlib import Path
import random

from .loading import read_json
from .schema import DatasetPartition, DatasetRole, DatasetValidationError, DataLeakageError, ExperimentDataset, Split, validate_independent_datasets


def dataset_fingerprint(dataset: ExperimentDataset) -> str:
    image_hashes = {s.image: sha256(s.image.read_bytes()).hexdigest() for s in {s.image: s for s in dataset.samples}.values()}
    records = [{"id":s.sample_id, "image":str(s.image), "image_sha256":image_hashes[s.image],
                "level":s.target_level.value, "scene":s.scene, "category":s.category,
                "reference_vocabulary":s.reference_vocabulary, "reference_relevance":dict(s.reference_relevance), "ground_truth":dict(s.ground_truth or {}), "group_id":s.group_id,
                "annotation_status":s.annotation_status, "reference_annotations":dict(s.reference_annotations or {})} for s in sorted(dataset.samples,key=lambda s:s.sample_id)]
    meta = dataset.metadata
    return sha256(json.dumps({"name":meta.dataset_name,"version":meta.dataset_version,
        "role":meta.dataset_role.value,"source":meta.source,"samples":records},sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class DatasetASplits:
    development: DatasetPartition
    internal_test: DatasetPartition
    manifest_path: Path


def split_dataset_a(dataset: ExperimentDataset, manifest_path: str | Path, *,
                    development_fraction: float = 0.8, seed: int = 42,
                    stratify: bool = True) -> DatasetASplits:
    """Create once or validate/reuse an existing complete split manifest.

    Target development size is nearest integer to n*f, bounded to [1,n-1].
    Stratified allocation uses proportional quotas/largest remainders. It keeps
    both splits in strata with >=2 samples whenever globally feasible; rare
    singleton or incompatible quotas cannot guarantee per-scene representation.
    Input order does not matter: IDs/groups are sorted before seeded shuffling.
    Existing manifests never silently regenerate after dataset/config changes.
    """
    if dataset.metadata.dataset_role == DatasetRole.FINAL_BLIND_HOLDOUT:
        raise DataLeakageError("Final blind holdout cannot enter development splitting/CV")
    if dataset.metadata.dataset_role != DatasetRole.DEVELOPMENT_SOURCE:
        raise DatasetValidationError("Only Dataset A development_source can be split")
    if isinstance(development_fraction,bool) or not isfinite(development_fraction) or not 0 < development_fraction < 1:
        raise DatasetValidationError("development_fraction must be in (0,1)")
    if isinstance(seed,bool) or not isinstance(seed,int) or not isinstance(stratify,bool):
        raise DatasetValidationError("seed must be integer and stratify boolean")
    image_groups = {}
    labels_by_group = {}
    hash_groups = {}
    for sample in dataset.samples:
        key = sample.group_id or str(sample.image)
        image_groups.setdefault(key, []).append(sample.sample_id)
        label = (sample.category or sample.scene or "__unlabeled__") if stratify else "__all__"
        if key in labels_by_group and labels_by_group[key] != label:
            raise DatasetValidationError("Image group has conflicting strata")
        labels_by_group[key] = label
        if sample.image_sha256:
            if sample.image_sha256 in hash_groups and hash_groups[sample.image_sha256] != key:
                raise DataLeakageError("Duplicate SHA-256 across image groups")
            hash_groups[sample.image_sha256] = key
    # Resolved physical paths must also remain one group.
    path_groups = {}
    for sample in dataset.samples:
        key = sample.group_id or str(sample.image)
        if sample.image in path_groups and path_groups[sample.image] != key:
            raise DataLeakageError("Physical image assigned to multiple groups")
        path_groups[sample.image] = key
    n = len(image_groups)
    if n < 2:
        raise DatasetValidationError("Dataset A requires at least 2 samples")
    path = Path(manifest_path)
    fingerprint = dataset_fingerprint(dataset)
    settings = {"development_fraction":development_fraction,"seed":seed,"stratify":stratify}
    target = min(n-1,max(1,floor(n*development_fraction+0.5)))
    if not path.exists():
        groups = {}
        for key in sorted(image_groups):
            groups.setdefault(labels_by_group[key], []).append(key)
        labels = sorted(groups)
        minimum = {label:1 if len(groups[label])>=2 else 0 for label in labels}
        maximum = {label:len(groups[label])-1 if len(groups[label])>=2 else 1 for label in labels}
        if not sum(minimum.values()) <= target <= sum(maximum.values()):
            minimum = dict.fromkeys(labels,0)
            maximum = {label:len(groups[label]) for label in labels}
        ideal = {label:len(groups[label])*development_fraction for label in labels}
        quotas = {label:min(maximum[label],max(minimum[label],floor(ideal[label]))) for label in labels}
        while sum(quotas.values()) < target:
            label = max((label for label in labels if quotas[label]<maximum[label]),key=lambda label:(ideal[label]-quotas[label],label))
            quotas[label] += 1
        while sum(quotas.values()) > target:
            label = max((label for label in labels if quotas[label]>minimum[label]),key=lambda label:(quotas[label]-ideal[label],label))
            quotas[label] -= 1
        rng = random.Random(seed)
        development, internal = [],[]
        for label in labels:
            rng.shuffle(groups[label])
            development.extend(groups[label][:quotas[label]])
            internal.extend(groups[label][quotas[label]:])
        payload = {"schema_version":1,"dataset_name":dataset.metadata.dataset_name,
                   "dataset_version":dataset.metadata.dataset_version,"fingerprint":fingerprint,
                   "settings":settings,"development":sorted(i for g in development for i in image_groups[g]),
                   "internal_test":sorted(i for g in internal for i in image_groups[g]),
                   "grouping":"physical_image", "development_groups":sorted(development), "internal_test_groups":sorted(internal)}
        path.parent.mkdir(parents=True,exist_ok=True)
        try:
            # Exclusive creation avoids overwriting another experiment manifest.
            with path.open("x",encoding="utf-8") as stream:
                stream.write(json.dumps(payload,indent=2)+"\n")
        except FileExistsError:
            pass
    manifest = read_json(path)
    if not isinstance(manifest,dict) or manifest.get("schema_version") != 1 or manifest.get("dataset_name") != dataset.metadata.dataset_name or manifest.get("dataset_version") != dataset.metadata.dataset_version or manifest.get("fingerprint") != fingerprint or manifest.get("settings") != settings:
        raise DatasetValidationError("Split manifest mismatch; use an explicit new manifest for a new experiment")
    by_id = {sample.sample_id:sample for sample in dataset.samples}
    development, internal = manifest.get("development"),manifest.get("internal_test")
    if not isinstance(development,list) or not isinstance(internal,list) or any(not isinstance(i,str) for i in development+internal):
        raise DatasetValidationError("Invalid manifest sample IDs")
    dev_ids, test_ids = set(development), set(internal)
    dev_groups = {g for g, ids in image_groups.items() if set(ids) <= dev_ids}
    test_groups = {g for g, ids in image_groups.items() if set(ids) <= test_ids}
    if dev_groups & test_groups or dev_groups | test_groups != set(image_groups):
        raise DataLeakageError("Manifest separates CEFR variants of an image")
    if len(dev_groups)!=target or not internal or len(set(development+internal))!=len(dataset.samples) or len(development)+len(internal)!=len(dataset.samples) or set(development+internal)!=set(by_id):
        raise DatasetValidationError("Manifest must cover samples exactly once with the requested split size")
    return DatasetASplits(DatasetPartition(dataset,Split.DEVELOPMENT,tuple(by_id[i] for i in development)),
                          DatasetPartition(dataset,Split.INTERNAL_TEST,tuple(by_id[i] for i in internal)),path)


@dataclass(frozen=True)
class ExperimentData:
    dataset_a: DatasetASplits
    cross_domain_test: DatasetPartition


def prepare_experiment_data(dataset_a: ExperimentDataset, dataset_b: ExperimentDataset,
                            manifest_path: str | Path, **split_settings) -> ExperimentData:
    """Validate A/B independence before creating the in-domain manifest."""
    validate_independent_datasets(dataset_a,dataset_b)
    splits = split_dataset_a(dataset_a,manifest_path,**split_settings)
    return ExperimentData(splits,DatasetPartition(dataset_b,Split.CROSS_DOMAIN_TEST,dataset_b.samples))
