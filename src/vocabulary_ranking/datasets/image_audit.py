"""Strict runtime-compatible preflight, without inference or dataset selection."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from PIL import Image
from ..vision.preprocessing import load_image, SUPPORTED_EXTENSIONS
from ..vision.errors import ImageInputError, ImageFileNotFoundError, CorruptedImageError


def image_details(path):
    path = Path(path).resolve()
    actual = None
    try:
        with Image.open(path) as image:
            actual = image.format
    except (OSError, ValueError):
        pass
    return {'absolute_image_path': str(path), 'extension': path.suffix, 'actual_format': actual}


def audit_datasets(paths):
    """Decode each physical image once using exactly load_image's rules.

    Read envelopes before schema validation so missing files are also reported.
    Every failure retains all CEFR variants and dataset identity.
    """
    report = {'validation': 'vision.preprocessing.load_image', 'datasets': [], 'failures': []}
    for filename in paths:
        filename = Path(filename).resolve()
        data = json.loads(filename.read_text())
        images = defaultdict(list)
        for sample in data['samples']:
            images[(filename.parent / sample['image']).resolve()].append(sample)
        counts = Counter(valid=0, missing=0, corrupt=0, extension_mismatch=0, unreadable=0, invalid=0)
        for path, samples in images.items():
            try:
                prepared = load_image(path)
                prepared.rgb.close()
                counts['valid'] += 1
            except (ImageInputError, OSError) as exc:
                details = image_details(path)
                if isinstance(exc, ImageFileNotFoundError): category = 'missing'
                elif isinstance(exc, PermissionError) or isinstance(exc.__cause__, PermissionError): category = 'unreadable'
                elif details['actual_format'] and SUPPORTED_EXTENSIONS.get(path.suffix.lower()) != details['actual_format']: category = 'extension_mismatch'
                elif isinstance(exc, CorruptedImageError): category = 'corrupt'
                else: category = 'invalid'
                counts[category] += 1
                report['failures'].append({**details, 'dataset': data['metadata']['dataset_name'],
                    'dataset_file': str(filename), 'scenario': 'cross_domain_test' if data['metadata'].get('dataset_role') == 'external_test' else 'dataset_a_preflight', 'category': category, 'error': str(exc),
                    'samples': [{k: s.get(k) for k in ('sample_id', 'group_id', 'target_level')} for s in samples]})
        report['datasets'].append({'dataset': data['metadata']['dataset_name'], 'dataset_file': str(filename),
                                   'unique_images': len(images), 'counts': dict(counts)})
    report['passed'] = not report['failures']
    return report


def require_strict_preflight(paths, output=None):
    report = audit_datasets(paths)
    if output is not None:
        from ..evaluation.checkpoints import atomic_json
        atomic_json(output, report)
    if not report['passed']:
        raise ValueError(f"Strict image preflight failed: {len(report['failures'])} images; "
                         f"first={report['failures'][0]}; report={output}")
    return report


def rank_sample(pipeline, sample, dataset, scenario, k):
    """Attach sample context to any inference failure; preserve its exception type."""
    try:
        return pipeline.rank_vocabulary(sample.image, sample.target_level.value, k)
    except Exception as exc:
        context = {**image_details(sample.image), 'dataset': dataset, 'scenario': scenario,
                   'sample_id': sample.sample_id, 'group_id': sample.group_id,
                   'target_level': sample.target_level.value}
        exc.add_note('Experiment sample: ' + json.dumps(context, sort_keys=True))
        import logging
        logging.getLogger(__name__).error('Inference failed: %s; context=%s', exc, context)
        raise
