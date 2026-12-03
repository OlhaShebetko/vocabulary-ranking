"""Lossless repair of prepared SUN copies; originals and annotations are retained."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from PIL import Image, ImageOps
from ..vision.preprocessing import load_image
from ..evaluation.checkpoints import atomic_json, file_hash


def repair_sun_images(dataset_b, report, report_dir):
    dataset_b, report_dir = Path(dataset_b).resolve(), Path(report_dir).resolve()
    data = json.loads(dataset_b.read_text())
    if data['metadata']['dataset_role'] != 'external_test':
        raise ValueError('Repair accepts only the prepared external SUN397 dataset')
    roots = set()
    for row in data['samples']:
        source = Path(row['image']).resolve()
        root = next((p for p in source.parents if (p/'subset_manifest.json').is_file()), None)
        if root is None: raise ValueError('SUN repair requires a compact subset manifest')
        roots.add(root)
    if len(roots) != 1: raise ValueError('Expected one compact SUN397 root')
    root = roots.pop()
    manifest_path = root/'subset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    failures = [f for f in report['failures'] if Path(f.get('dataset_file', dataset_b)).resolve() == dataset_b]
    if any(f['category'] != 'extension_mismatch' for f in failures):
        raise ValueError('Automatic repair is limited to verified static format mismatches')
    if not failures: return []
    backup = report_dir/'original_preparation'
    backup.mkdir(parents=True, exist_ok=True)
    for path in (dataset_b, manifest_path):
        destination = backup/path.name
        if destination.exists(): raise ValueError(f'Repair backup already exists: {destination}; inspect instead of overwriting')
        shutil.copy2(path, destination)
    operations = []
    # Validate all source pixels and destinations before publication.
    for failure in failures:
        old = Path(failure['absolute_image_path']).resolve()
        if not old.is_relative_to(root): raise ValueError('Repair path escapes compact SUN root')
        new = old.with_suffix('.png')
        if new.exists(): raise ValueError(f'Repair destination exists: {new}')
        with Image.open(old) as original:
            if getattr(original, 'n_frames', 1) != 1: raise ValueError('Animated images cannot be losslessly repaired by selecting a frame')
            original.verify()
        with Image.open(old) as original:
            original.load()
            rgb = ImageOps.exif_transpose(original).convert('RGB')
            old_pixels = rgb.tobytes()
            temporary = new.with_suffix('.png.partial')
            rgb.save(temporary, format='PNG', optimize=False)
            with Image.open(temporary) as check:
                check.load()
                if check.convert('RGB').tobytes() != old_pixels or check.size != rgb.size:
                    raise ValueError('Lossless RGB round-trip failed')
            temporary.rename(new)
            load_image(new).rgb.close()
        original_backup = backup/'images'/old.relative_to(root)
        original_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, original_backup)
        operations.append({'original_path':str(old), 'prepared_path':str(new), 'original_format':failure['actual_format'],
            'original_sha256':file_hash(old), 'prepared_sha256':file_hash(new), 'backup_path':str(original_backup),
            'rule':'static EXIF-oriented RGB pixels preserved exactly in lossless PNG', 'rgb_pixels_equal':True})
    atomic_json(report_dir/'repair_journal.json', {'status':'files_prepared', 'operations':operations})
    for operation in operations:
        old,new = Path(operation['original_path']),Path(operation['prepared_path'])
        for row in data['samples']:
            if Path(row['image']).resolve() == old:
                row['image'] = str(new)
                row['image_sha256'] = operation['prepared_sha256']
        found = False
        for record in manifest['images']:
            if record['relative_path'] == old.relative_to(root).as_posix():
                if record['sha256'] != operation['original_sha256']: raise ValueError('Source manifest hash mismatch')
                record['source_relative_path'] = old.relative_to(root).as_posix()
                record['source_sha256'] = operation['original_sha256']
                record['relative_path'] = new.relative_to(root).as_posix()
                record['sha256'] = operation['prepared_sha256']
                record['size_bytes'] = new.stat().st_size
                found = True
        if not found: raise ValueError('Source missing from compact manifest')
    manifest['preparation_repairs'] = {'timestamp':datetime.now(timezone.utc).isoformat(), 'operations':operations,
                                     'source_manifest_sha256':file_hash(backup/manifest_path.name)}
    # References/acquisition metadata still identifies the original archive selection.
    atomic_json(dataset_b, data)
    atomic_json(manifest_path, manifest)
    for operation in operations:
        old = Path(operation['original_path'])
        if file_hash(old) != file_hash(operation['backup_path']): raise ValueError('Original backup changed')
        old.unlink()  # only the five owned compact copies, after verified backup and publication
    atomic_json(report_dir/'repair_journal.json', {'status':'completed', 'operations':operations})
    return operations
