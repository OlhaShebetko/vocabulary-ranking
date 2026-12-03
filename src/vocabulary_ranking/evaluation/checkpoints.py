"""Atomic, fail-closed criterion-matrix checkpoints. Never cache tuning decisions."""
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from ..criteria.evaluator import CandidateEvaluation, CriterionMatrix
from ..models import CEFRLevel, ContextEvidence, CriterionScores, VocabularyCandidate

log = logging.getLogger(__name__)


class CheckpointMismatchError(ValueError):
    """Checkpoint provenance or completed payload does not match this run."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, data):
    """Publish only a fully flushed valid JSON document by atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.partial', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists(): Path(temporary).unlink()


def matrix_payload(matrix):
    from .experiments import _plain
    return _plain(matrix)


def read_matrix(data):
    values = dict(data)
    rows = []
    for raw in values.pop('rows'):
        row = dict(raw)
        candidate = dict(row['candidate'])
        candidate['sources'] = tuple(candidate['sources'])
        row['candidate'] = VocabularyCandidate(**candidate)
        row['raw_scores'] = CriterionScores(**row['raw_scores'])
        if row['normalized_scores'] is not None:
            row['normalized_scores'] = CriterionScores(**row['normalized_scores'])
        rows.append(CandidateEvaluation(**row))
    values['rows'] = tuple(rows)
    values['target_level'] = CEFRLevel(values['target_level'])
    values['image_source'] = Path(values['image_source'])
    values['context_provenance'] = tuple(ContextEvidence(**x) for x in values['context_provenance'])
    values['columns'] = tuple(values['columns'])
    matrix = CriterionMatrix(**values)
    matrix.as_values(normalized=True)
    return matrix


class InferenceCheckpoints:
    """Cache only completed matrices under exact run/config/image/level keys.

    JSON uses explicit constructors, not pickle. Partial files are ignored;
    malformed completed JSON or any metadata mismatch fails closed.
    """
    def __init__(self, directory, binding, *, resume=False):
        self.directory = Path(directory)
        self.binding = binding
        self.binding_hash = digest(binding)
        self.reused = self.computed = 0
        metadata = self.directory / 'metadata.json'
        if metadata.exists():
            if not resume:
                raise CheckpointMismatchError('Existing checkpoints require --resume')
            if json.loads(metadata.read_text()) != binding:
                raise CheckpointMismatchError('Checkpoint metadata differs: configuration/datasets/split/seed/code/environment')
        else:
            if self.directory.exists() and any(self.directory.glob('**/sample-*.json')):
                raise CheckpointMismatchError('Completed samples lack checkpoint metadata')
            atomic_json(metadata, binding)

    def attach(self, pipeline):
        if getattr(pipeline, '_inference_checkpoints', None) is self:
            return pipeline
        # Load lazy adapters once so keys include actual weights/device provenance,
        # not an uninitialized placeholder that could drift between invocations.
        components = (pipeline.detector, getattr(pipeline.context_analyzer, 'backend', None),
                      getattr(getattr(pipeline.scorer, 'semantic', None), 'backend', None))
        for component in components:
            loader = getattr(component, 'load', None)
            if callable(loader): loader()
        original = pipeline.rank_vocabulary
        from .experiments import _pipeline_settings
        def rank(image_path, target_cefr, top_k, **kwargs):
            path = Path(image_path).resolve()
            # Verify bytes on every request; an in-process changed image cannot hit stale results.
            image_hash = file_hash(path)
            expected = self.binding.get('image_sha256', {}).get(str(path))
            if expected is not None and image_hash != expected:
                raise CheckpointMismatchError(f'Image changed after checkpoint preflight: {path}')
            settings = _pipeline_settings(pipeline)
            from ..inference.runtime import pipeline_inference_metadata
            inference = pipeline_inference_metadata(pipeline)
            key = {'binding_hash': self.binding_hash, 'pipeline': settings, 'inference': inference, 'image': str(path),
                   'image_sha256': image_hash, 'target_cefr': target_cefr, 'top_k': top_k, 'options': kwargs}
            config_hash = digest(settings)
            destination = self.directory / config_hash / ('sample-' + digest(key) + '.json')
            if destination.exists():
                document = json.loads(destination.read_text())
                if document['key'] != key or document['payload_hash'] != digest(document['matrix']):
                    raise CheckpointMismatchError(f'Completed checkpoint corrupted/incompatible: {destination}')
                matrix = read_matrix(document['matrix'])
                if matrix.image_source != path or matrix.target_level.value != target_cefr:
                    raise CheckpointMismatchError('Checkpoint image/level differs')
                self.reused += 1
                log.info('Checkpoint reused image=%s level=%s reused=%d computed=%d', path, target_cefr, self.reused, self.computed)
                return SimpleNamespace(criterion_matrix=matrix)
            result = original(image_path, target_cefr, top_k, **kwargs)
            payload = matrix_payload(result.criterion_matrix)
            read_matrix(payload)  # validate before marking complete
            atomic_json(destination, {'key': key, 'matrix': payload, 'payload_hash': digest(payload)})
            self.computed += 1
            log.info('Checkpoint completed image=%s level=%s reused=%d computed=%d', path, target_cefr, self.reused, self.computed)
            return result
        pipeline.rank_vocabulary = rank
        pipeline._inference_checkpoints = self
        return pipeline

    def report_partition(self, pipeline, partition, phase):
        from .experiments import _pipeline_settings
        from ..inference.runtime import pipeline_inference_metadata
        settings = _pipeline_settings(pipeline)
        inference = pipeline_inference_metadata(pipeline)
        config_hash = digest(settings)
        present, remaining = [], []
        for sample in partition.samples:
            path = sample.image.resolve()
            image_hash = self.binding.get('image_sha256', {}).get(str(path)) or file_hash(path)
            key = {'binding_hash': self.binding_hash, 'pipeline': settings, 'inference': inference,
                   'image': str(path), 'image_sha256': image_hash, 'target_cefr': sample.target_level.value,
                   'top_k': 5, 'options': {}}
            destination = self.directory / config_hash / ('sample-' + digest(key) + '.json')
            (present if destination.exists() else remaining).append(sample)
        log.info('Checkpoint plan phase=%s reusable_samples=%d remaining_samples=%d reusable_images=%d remaining_images=%d',
                 phase, len(present), len(remaining), len({s.image for s in present}), len({s.image for s in remaining}))

    def inventory(self):
        files = list(self.directory.glob('*/sample-*.json'))
        images = set()
        for path in files:
            data = json.loads(path.read_text())
            if data['key']['binding_hash'] != self.binding_hash or data['payload_hash'] != digest(data['matrix']):
                raise CheckpointMismatchError(f'Invalid completed checkpoint: {path}')
            read_matrix(data['matrix'])
            images.add(data['key']['image'])
        return {'completed_matrices': len(files), 'completed_unique_images': len(images)}
