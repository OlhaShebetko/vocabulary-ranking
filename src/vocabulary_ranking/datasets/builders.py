"""Local COCO val2017 and SUN397 preparation, grouped before CEFR expansion."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile
from PIL import Image
from ..vision.errors import ImageInputError

from .loading import read_json
from .schema import (DatasetMetadata, ExperimentDataset, ExperimentSample, DatasetValidationError,
                     DataLeakageError, validate_independent_datasets)
from .splitting import split_dataset_a

TARGETS = ("A2", "B1", "B2")


def _image(path, root, dimensions=None):
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise DatasetValidationError(f"Image path escapes dataset root: {path}")
    if not path.is_file():
        raise DatasetValidationError(f"Missing image: {path}")
    try:
        from ..vision.preprocessing import load_image
        prepared = load_image(path)
        # Annotation dimensions refer to encoded pixels, before EXIF orientation.
        with Image.open(path) as image:
            size = image.size
        prepared.rgb.close()
        if dimensions is not None and tuple(dimensions) != size:
            raise ValueError("Dimensions differ from COCO metadata")
    except (ImageInputError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise DatasetValidationError(f"Corrupt/invalid image {path}: {exc}") from exc
    return path, sha256(path.read_bytes()).hexdigest()


def _unique(records, name):
    if not isinstance(records, list):
        raise DatasetValidationError(f"{name} must be a list")
    output = {}
    for record in records:
        if not isinstance(record, dict) or isinstance(record.get('id'), bool) or not isinstance(record.get('id'), int):
            raise DatasetValidationError(f"Invalid {name} ID")
        if record['id'] in output:
            raise DatasetValidationError(f"Duplicate {name} ID: {record['id']}")
        output[record['id']] = record
    return output


def _duplicates(samples):
    groups = defaultdict(set)
    for sample in samples:
        groups[sample.image_sha256].add(sample.group_id)
    return {key: sorted(values) for key, values in groups.items() if len(values) > 1}


def coco_images(val2017, annotations, *, expected_images=5000):
    root, ann = Path(val2017).resolve(), Path(annotations).resolve()
    instances_path, captions_path = ann/'instances_val2017.json', ann/'captions_val2017.json'
    instances, captions = read_json(instances_path), read_json(captions_path)
    images = _unique(instances['images'], 'COCO images')
    caption_images = _unique(captions['images'], 'COCO caption images')
    if images != caption_images:
        raise DatasetValidationError("COCO caption/instance image metadata disagree")
    if isinstance(expected_images, bool) or not isinstance(expected_images, int) or len(images) != expected_images:
        raise DatasetValidationError(f"Expected {expected_images} COCO images, got {len(images)}")
    categories = _unique(instances['categories'], 'COCO categories')
    if any(not isinstance(v.get('name'), str) or not v['name'].strip() for v in categories.values()):
        raise DatasetValidationError("Invalid COCO category name")
    objects, human = defaultdict(list), defaultdict(list)
    from math import isfinite
    for row in _unique(instances['annotations'], 'COCO objects').values():
        if row.get('image_id') not in images or row.get('category_id') not in categories:
            raise DatasetValidationError("Foreign COCO annotation image/category ID")
        bbox = row.get('bbox')
        if not isinstance(bbox, list) or len(bbox) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) for v in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
            raise DatasetValidationError("Invalid COCO bbox")
        obj = dict(row)
        obj['label'] = categories[row['category_id']]['name']
        objects[row['image_id']].append(obj)
    for row in _unique(captions['annotations'], 'COCO captions').values():
        if row.get('image_id') not in images or not isinstance(row.get('caption'), str) or not row['caption'].strip():
            raise DatasetValidationError("Invalid COCO human caption")
        human[row['image_id']].append(dict(row))
    samples = []
    distribution = Counter()
    for image_id, row in sorted(images.items()):
        if not human[image_id]:
            raise DatasetValidationError(f"Missing human captions for COCO image {image_id}")
        path, digest = _image(root/row['file_name'], root, (row['width'], row['height']))
        labels = sorted({o['label'] for o in objects[image_id]})
        distribution.update(labels)
        # Multi-label reduction only for stratification: globally rarest label,
        # then alphabetic tie. It does not create a scene/gold relevance label.
        samples.append((image_id, path, digest, labels))
    output = []
    for image_id, path, digest, labels in samples:
        primary = min(labels, key=lambda label: (distribution[label], label)) if labels else '__no_objects__'
        output.append(ExperimentSample(f'coco2017_{image_id}', path, 'A2', (), {}, category=primary,
            group_id=f'coco2017_{image_id}', image_sha256=digest, annotation_status='pending_expert',
            reference_annotations={'source': 'official COCO 2017 validation', 'image_id': image_id,
                'objects': sorted(objects[image_id], key=lambda o:o['id']),
                'human_captions': sorted(human[image_id], key=lambda c:c['id']), 'categories': labels}))
    if _duplicates(output):
        raise DataLeakageError(f"Duplicate COCO image hashes: {_duplicates(output)}")
    return ExperimentDataset(DatasetMetadata('MS COCO 2017 validation', '2017-val', 'development_source',
        'https://cocodataset.org/; official instances_val2017.json and captions_val2017.json', len(output)), tuple(output))


def sun_subset(sun_root, *, categories=100, per_category=20, seed=42):
    root = Path(sun_root).resolve()
    from .sun_selection import class_names, select_sun_paths, IMAGE_SUFFIXES
    from .sun_acquisition import validate_compact_manifest
    names = class_names((root/'ClassName.txt').read_text(encoding='utf-8-sig'))
    compact = validate_compact_manifest(root,categories=categories,per_category=per_category,seed=seed)
    def files(name):
        return [p for p in (root/name.lstrip('/')).rglob('*')
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    _, selected = select_sun_paths(names,files,categories=categories,per_category=per_category,seed=seed)
    acquisition = None
    if compact:
        acquisition = {**compact['mirror_source'], 'archive_sha256':compact['archive']['sha256'],
                       'selection_seed':seed, 'manifest_sha256':sha256((root/'subset_manifest.json').read_bytes()).hexdigest()}
    source_paths = {r['relative_path']: r.get('source_relative_path', r['relative_path'])
                    for r in compact['images']} if compact else {}
    samples = []
    for name,file in selected:
        path,digest = _image(file,root)
        relative = path.relative_to(root).as_posix()
        source_relative = source_paths.get(relative, relative)
        group = 'sun397_' + sha256(source_relative.encode()).hexdigest()[:24]
        annotations = {'source':'official SUN397 directory/class label','relative_image':relative,'scene_category':name}
        if acquisition:
            annotations['acquisition'] = acquisition
        samples.append(ExperimentSample(group,path,'A2',(),{},scene=name,category=name,
            group_id=group,image_sha256=digest,annotation_status='pending_expert',reference_annotations=annotations))
    if _duplicates(samples):
        raise DataLeakageError(f"Duplicate selected SUN image hashes: {_duplicates(samples)}")
    return ExperimentDataset(DatasetMetadata('SUN397 stratified subset', 'SUN397-local-v1', 'external_test',
        'https://vision.princeton.edu/projects/2010/SUN/; ClassName.txt' +
        (f"; mirror=https://huggingface.co/{compact['mirror_source']['repository']}@{compact['mirror_source']['revision']}" if compact else ''), len(samples)), tuple(samples))


def _expand(dataset):
    samples = tuple(replace(s, sample_id=f'{s.group_id}_{level}', target_level=level)
                    for s in dataset.samples for level in TARGETS)
    return ExperimentDataset(replace(dataset.metadata, number_of_samples=len(samples)), samples)


def _stats(dataset):
    unique = {s.group_id: s for s in dataset.samples}
    categories = Counter()
    for s in unique.values():
        categories.update(s.reference_annotations.get('categories', [s.category]))
    return {'unique_images': len(unique), 'samples': len(dataset.samples),
            'samples_per_target_level': dict(Counter(s.target_level.value for s in dataset.samples)),
            'scene_category_distribution': dict(sorted(categories.items())),
            'primary_stratum_distribution': dict(sorted(Counter(s.category for s in unique.values()).items())),
            'duplicate_hashes': _duplicates(dataset.samples),
            'reference_scopes':dict(Counter((s.ground_truth or {}).get('type','pending') for s in dataset.samples)),
            'empty_reference_image_levels':sum(not s.reference_vocabulary for s in dataset.samples)}


def prepare_image_datasets(val2017, annotations, sun_root, *, output_dir='data', seed=42,
                           expected_coco_images=5000, sun_categories=100, sun_per_category=20,
                           cefr_lexicon='data/cefr.csv', lexical_statistics='data/lexical_statistics.csv'):
    """All COCO images -> grouped 80/20 -> level expansion; SUN is external only.

    Official evidence supplies independent automatic reference proxies.
    No model predictions or invented human/expert judgments are used.
    Existing datasets are never overwritten after different selection settings.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DatasetValidationError("seed must be an integer")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    from ..evaluation.experiments import _plain
    report = {'seed': seed, 'target_levels': list(TARGETS), 'status': 'preparing',
              'missing_corrupt_files': [], 'cross_dataset_overlap': [], 'annotation_status': 'pending_expert'}
    try:
        a_images = coco_images(val2017, annotations, expected_images=expected_coco_images)
        b_images = sun_subset(sun_root, categories=sun_categories, per_category=sun_per_category, seed=seed)
        validate_independent_datasets(a_images, b_images)
        # This is the first split, before any CEFR variant exists.
        with tempfile.TemporaryDirectory() as tmp:
            first = split_dataset_a(a_images, Path(tmp)/'images.json', seed=seed)
            expected_dev = {s.group_id for s in first.development.samples}
        from .ground_truth import AnnotationReferenceBuilder
        references = AnnotationReferenceBuilder(cefr_lexicon, lexical_statistics)
        a, b = references.references(_expand(a_images)), references.references(_expand(b_images))
        report['annotation_status'] = 'independent_automatic_reference_proxy'
        report['reference_rules'] = 'reference-v1; COCO official annotations; SUN scene-label-only'
        report['lexical_resources_sha256'] = references.resources
        # Write only after input validation, independence and persisted split validation.
        for name, dataset in (('dataset_a.json', a), ('dataset_b.json', b)):
            path = output/name
            if path.exists() and read_json(path) != _plain(dataset):
                raise DatasetValidationError(f"Existing {name} differs; use a new output directory")
        split = split_dataset_a(a, output/'splits/dataset_a_split.json', seed=seed)
        if {s.group_id for s in split.development.samples} != expected_dev:
            raise DataLeakageError("Image split changed after CEFR expansion")
        report.update(status='prepared_with_independent_automatic_references', dataset_a=_stats(a), dataset_b=_stats(b),
            development={'unique_images': len(expected_dev), 'samples': len(split.development.samples)},
            internal_test={'unique_images': len({s.group_id for s in split.internal_test.samples}),
                           'samples': len(split.internal_test.samples)},
            annotations_sha256={name:sha256((Path(annotations)/name).read_bytes()).hexdigest()
                for name in ('instances_val2017.json', 'captions_val2017.json')},
            sun_classes_sha256=sha256((Path(sun_root)/'ClassName.txt').read_bytes()).hexdigest())
        for name, dataset in (('dataset_a.json', a), ('dataset_b.json', b)):
            (output/name).write_text(json.dumps(_plain(dataset), indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.update(status='failed', error=str(exc))
        if 'Missing' in str(exc) or 'Corrupt' in str(exc):
            report['missing_corrupt_files'].append(str(exc))
        if 'overlap' in str(exc):
            report['cross_dataset_overlap'].append(str(exc))
        if 'Duplicate' in str(exc):
            report['duplicate_hash_error'] = str(exc)
        (output/'dataset_statistics.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
        if isinstance(exc, DatasetValidationError):
            raise
        raise DatasetValidationError(f"Malformed dataset input: {exc}") from exc
    (output/'dataset_statistics.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
    return report
