"""Pinned SUN397 mirror acquisition and compact, evaluation-only extraction.

A monolithic gzip tar needs a complete download. Two sequential decompression
passes index the original population and then write only the selected images.
No full extraction, alternative dataset, reservoir sampler or tuning is used.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import tarfile
import tempfile

from .schema import DatasetValidationError, DataLeakageError
from .sun_selection import class_names, select_sun_paths, validate_selection_settings, IMAGE_SUFFIXES
from ..inference.runtime import file_hash

REPOSITORY = 'zhengli97/SUN397_Dataset'
REVISION = '99bbf6ad18ca4f01e47f8f96ca1a8b7e53cb235a'
ARCHIVE = 'SUN397.tar.gz'
ARCHIVE_SHA256 = 'f404130965a7ad77bed5ececc71e720ab50f3cc1e1bb257257610d38f3b928ec'
ARCHIVE_SIZE = 39077296924
ORIGINAL_SOURCE = 'https://vision.princeton.edu/projects/2010/SUN/'


class SUNDownloadError(RuntimeError):
    """Mirror/download/cache failure; no silent dataset or revision substitution."""


def _safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        raise DatasetValidationError(f'Unsafe archive path: {name}')
    return path


def _index(archive):
    """Index member paths, keeping no image payloads and no extracted full tree."""
    names, class_text, prefix = set(), None, None
    images = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            name = _safe_name(member.name)
            if member.isdir():
                continue
            if name in names:
                raise DatasetValidationError(f'Duplicate archive member: {name}')
            names.add(name)
            if name.name == 'ClassName.txt':
                if class_text is not None or not member.isfile() or member.size > 1024*1024:
                    raise DatasetValidationError('Invalid/multiple ClassName.txt in archive')
                stream = tar.extractfile(member)
                if stream is None:
                    raise DatasetValidationError('Cannot read ClassName.txt')
                class_text = stream.read().decode('utf-8-sig')
                prefix = name.parent
            elif name.suffix.lower() in IMAGE_SUFFIXES:
                if not member.isfile():
                    raise DatasetValidationError(f'Image is not a regular archive file: {name}')
                images[name] = member.size
    if class_text is None:
        raise DatasetValidationError('SUN397 archive lacks ClassName.txt; no category labels are invented')
    names = class_names(class_text)
    pools = {}
    relative_members = {}
    for member in images:
        try:
            relative = member.relative_to(prefix)
        except ValueError:
            continue
        relative_members[relative] = member
    # Mirror directory.rglob behavior, including any nested files in a class.
    for category in names:
        directory = PurePosixPath(category.lstrip('/'))
        pools[category] = [p for p in relative_members if directory in p.parents]
    return class_text, names, pools, relative_members


def validate_compact_manifest(root, *, categories, per_category, seed):
    """Validate sealed selection parameters/files; return None for a full tree."""
    root = Path(root)
    path = root/'subset_manifest.json'
    if not path.exists():
        return None
    from .loading import read_json
    manifest = read_json(path)
    settings = {'categories':categories, 'per_category':per_category, 'seed':seed}
    if not isinstance(manifest,dict):
        raise DatasetValidationError('Compact SUN397 manifest must be an object')
    if (manifest.get('schema_version') != 1 or manifest.get('dataset_role') != 'external_test' or
        manifest.get('split') != 'cross_domain_test' or manifest.get('selection') != settings):
        raise DatasetValidationError('Compact SUN397 manifest/settings mismatch; prepare a new explicit subset')
    if file_hash(root/'ClassName.txt') != manifest.get('class_names_sha256'):
        raise DatasetValidationError('Compact SUN397 class labels changed')
    records = manifest.get('images', [])
    if not isinstance(records,list) or len(records) != categories*per_category:
        raise DatasetValidationError('Invalid compact SUN397 image count')
    paths, hashes, counts = set(), set(), Counter()
    from .builders import _image
    for record in records:
        relative = _safe_name(record['relative_path'])
        if relative in paths:
            raise DatasetValidationError('Duplicate compact SUN397 image path')
        paths.add(relative)
        _, digest = _image(root/str(relative),root)
        if digest != record['sha256']:
            raise DataLeakageError(f'Compact SUN397 image hash changed: {relative}')
        if digest in hashes:
            raise DataLeakageError('Duplicate compact SUN397 image hashes')
        hashes.add(digest)
        category = record['scene_category']
        if PurePosixPath(category.lstrip('/')) not in relative.parents:
            raise DatasetValidationError('Compact image/category disagreement')
        counts[category] += 1
    chosen, _ = select_sun_paths(class_names((root/'ClassName.txt').read_text(encoding='utf-8-sig')),
        lambda category: [p for p in paths if PurePosixPath(category.lstrip('/')) in p.parents], **settings)
    if manifest.get('selected_categories') != chosen or manifest.get('unique_images') != len(records):
        raise DatasetValidationError('Compact selection metadata mismatch')
    if set(counts) != set(chosen) or sorted(counts.values()) != [per_category]*categories:
        raise DatasetValidationError('Compact category counts/selection mismatch')
    actual = {PurePosixPath(p.relative_to(root).as_posix()) for p in root.rglob('*')
              if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if actual != paths:
        raise DatasetValidationError('Compact SUN397 image population changed')
    return manifest


def _a_hashes(dataset_a=None, coco_val2017=None):
    if dataset_a and coco_val2017:
        raise DatasetValidationError('Supply either Dataset A JSON or raw COCO directory')
    if dataset_a:
        from .loading import load_dataset
        from .schema import DatasetRole
        data = load_dataset(dataset_a)
        if data.metadata.dataset_role != DatasetRole.DEVELOPMENT_SOURCE:
            raise DatasetValidationError('Overlap check needs Dataset A development_source')
        paths = {s.image for s in data.samples}
    elif coco_val2017:
        root = Path(coco_val2017)
        if not root.is_dir():
            raise DatasetValidationError('COCO val2017 directory does not exist')
        paths = {p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
        if not paths:
            raise DatasetValidationError('COCO overlap check has no images')
    else:
        return set(), {'status':'not_checked', 'reason':'Supply --dataset-a or --coco-val2017; combined dataset builder checks before experiments'}
    hashes = {file_hash(p) for p in paths}
    return hashes, {'status':'checked', 'source':str(Path(dataset_a or coco_val2017).resolve()),
                    'unique_image_hashes':len(hashes), 'overlap_count':0}


def extract_subset(archive, output_dir, *, categories=100, per_category=20, seed=42,
                   expected_sha256=ARCHIVE_SHA256, source=None, dataset_a=None, coco_val2017=None):
    """Verify, select from full original population, atomically publish compact B."""
    archive, output = Path(archive).resolve(), Path(output_dir).resolve()
    source = source or {'repository':REPOSITORY,'repo_type':'model','revision':REVISION,
                        'url':f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{ARCHIVE}'}
    if not archive.is_file():
        raise SUNDownloadError(f'Archive missing: {archive}')
    print('Verifying complete SUN397 archive SHA-256...',file=__import__('sys').stderr)
    digest = file_hash(archive)
    if digest != expected_sha256:
        raise DatasetValidationError('SUN397 archive SHA-256 mismatch')
    a_hashes, overlap = _a_hashes(dataset_a, coco_val2017)
    if output.exists():
        manifest = validate_compact_manifest(output,categories=categories,per_category=per_category,seed=seed)
        if not manifest or manifest['archive']['sha256'] != digest or manifest['mirror_source'] != source:
            raise DatasetValidationError('Existing output differs; use a new explicit subset directory')
        if a_hashes & {r['sha256'] for r in manifest['images']}:
            raise DataLeakageError('Dataset A/SUN397 SHA-256 overlap')
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    print('Indexing the original SUN397 category/image population (first archive scan)...',file=__import__('sys').stderr)
    class_text, names, pools, relative_members = _index(archive)
    chosen, selected = select_sun_paths(names,lambda name:pools[name],categories=categories,per_category=per_category,seed=seed)
    print(f'Extracting {categories} categories x {per_category} selected images (second archive scan)...',file=__import__('sys').stderr)
    wanted = {relative_members[relative]:(category,relative) for category,relative in selected}
    with tempfile.TemporaryDirectory(prefix='.sun397-stage-',dir=output.parent) as temporary:
        stage = Path(temporary)/'SUN397';stage.mkdir()
        (stage/'ClassName.txt').write_text(class_text,encoding='utf-8')
        records, seen_hashes = [], set()
        from .builders import _image
        with tarfile.open(archive,'r|gz') as tar:
            for member in tar:
                name = _safe_name(member.name)
                if name not in wanted:
                    continue
                if not member.isfile():
                    raise DatasetValidationError('Selected image must be a regular file')
                category,relative = wanted.pop(name)
                destination = stage/str(relative);destination.parent.mkdir(parents=True,exist_ok=True)
                stream = tar.extractfile(member)
                if stream is None:
                    raise DatasetValidationError(f'Cannot read selected image: {name}')
                with destination.open('xb') as target:
                    shutil.copyfileobj(stream,target,length=1024*1024)
                if destination.stat().st_size != member.size:
                    raise DatasetValidationError(f'Truncated image: {name}')
                _, image_hash = _image(destination,stage)
                if image_hash in seen_hashes:
                    raise DataLeakageError('Duplicate selected SUN397 image SHA-256')
                if image_hash in a_hashes:
                    raise DataLeakageError('Dataset A/SUN397 SHA-256 overlap')
                seen_hashes.add(image_hash)
                records.append({'relative_path':relative.as_posix(),'scene_category':category,
                                'sha256':image_hash,'size_bytes':member.size})
        if wanted:
            raise DatasetValidationError('Selected archive images are missing')
        manifest = {'schema_version':1,'original_dataset':'SUN397, Princeton University',
            'original_source':ORIGINAL_SOURCE,'mirror_source':source,'dataset_role':'external_test',
            'split':'cross_domain_test','tuning_allowed':False,
            'archive':{'sha256':digest,'size_bytes':archive.stat().st_size,'filename':ARCHIVE},
            'selection':{'categories':categories,'per_category':per_category,'seed':seed},
            'selection_rule':'sorted categories -> Random(seed).sample -> sorted chosen categories -> sorted original image pools -> same RNG.sample -> sorted paths',
            'selected_categories':chosen,'original_category_count':len(names),
            'original_image_count':len(relative_members),'unique_images':len(records),
            'class_names_sha256':file_hash(stage/'ClassName.txt'),'images':sorted(records,key=lambda r:r['relative_path']),
            'duplicate_hashes':[],'dataset_a_overlap_check':overlap,
            'python_version':platform.python_version(),'prepared_at':datetime.now(timezone.utc).isoformat()}
        (stage/'subset_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        validate_compact_manifest(stage,categories=categories,per_category=per_category,seed=seed)
        # Never overwrite an existing destination, including a concurrently prepared subset.
        if output.exists():
            raise DatasetValidationError('Output was created concurrently; not overwritten')
        stage.rename(output)
    return manifest


def download_sun397(output_dir, *, cache_dir='.cache/datasets', categories=100, per_category=20,
                    seed=42, local_files_only=False, delete_archive=False, dataset_a=None, coco_val2017=None):
    """Resumable HF download of the pinned full archive, followed by compact B."""
    validate_selection_settings(categories,per_category,seed)
    if categories > 397:
        raise DatasetValidationError('SUN categories must be in [1,397]')
    a_hashes, current_overlap = _a_hashes(dataset_a,coco_val2017)
    cache = Path(cache_dir).expanduser().resolve()/ 'sun397'/REVISION
    expected = cache/ARCHIVE
    if delete_archive and Path(output_dir).resolve().is_relative_to(cache):
        raise DatasetValidationError('Compact subset must be outside archive cache before cleanup')
    source = {'repository':REPOSITORY,'repo_type':'model','revision':REVISION,
              'url':f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{ARCHIVE}'}
    # Validate completed compact output without forcing another 39GB download.
    if Path(output_dir).exists():
        manifest = validate_compact_manifest(output_dir,categories=categories,per_category=per_category,seed=seed)
        if not manifest or manifest.get('mirror_source') != source or manifest.get('archive',{}).get('sha256') != ARCHIVE_SHA256:
            raise DatasetValidationError('Existing SUN397 output provenance differs')
        if a_hashes & {r['sha256'] for r in manifest['images']}:
            raise DataLeakageError('Dataset A/SUN397 SHA-256 overlap')
    else:
        print('SUN397 mirror provides a monolithic archive: the full 39,077,296,924 bytes must download. Only selected images will be extracted.',file=__import__('sys').stderr)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise SUNDownloadError("Install '.[datasets]' to download SUN397") from exc
        try:
            path = Path(hf_hub_download(REPOSITORY,filename=ARCHIVE,repo_type='model',revision=REVISION,
                local_dir=str(cache),local_files_only=local_files_only)).resolve()
        except Exception as exc:
            raise SUNDownloadError(f'Cannot download pinned SUN397 mirror: {exc}; check network/cache. No alternate dataset is used.') from exc
        if path != expected:
            raise SUNDownloadError('Download returned a path outside the dedicated archive cache')
        if path.stat().st_size != ARCHIVE_SIZE:
            raise DatasetValidationError('SUN397 archive size differs from pinned mirror metadata')
        manifest = extract_subset(path,output_dir,categories=categories,per_category=per_category,seed=seed,
            expected_sha256=ARCHIVE_SHA256,source=source,dataset_a=dataset_a,coco_val2017=coco_val2017)
    # Only explicitly requested deletion of our dedicated archive; no full tree exists.
    if delete_archive and expected.is_file():
        if Path(output_dir).resolve().is_relative_to(cache):
            raise DatasetValidationError('Compact subset must be outside archive cache before cleanup')
        expected.unlink()
    return {**manifest,'output_dir':str(Path(output_dir).resolve()),'archive_cached':expected.is_file(),
            'current_dataset_a_overlap_check':current_overlap}
