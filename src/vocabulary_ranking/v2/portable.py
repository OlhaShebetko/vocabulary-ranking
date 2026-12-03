"""Portable final Proposed v2 inference, distinct from historical sealed replay.

Uses the existing final evaluator's image inference composition unchanged. No
reference labels, tuning, persisted inference cache, or historical seal inputs.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

from ..cli import to_json_data
from ..evaluation.checkpoints import atomic_json, file_hash, read_matrix
from ..inference.runtime import pipeline_inference_metadata
from ..ranking.ranker import WeightedSumRanker, top_k
from ..config import RankingWeights
from .final_evaluation import infer_image, LEVELS


# Digest of scientific parameters only: resource locations and runtime device
# may be rebound, but weights/formulas/model revisions cannot silently drift.
PARAMETERS_SHA256 = '16d3e2dda1e6c0b09175acdcc43efc703cac3d191ab76aea069057eaf6fdfa79'


def parameter_digest(config):
    value = deepcopy(config)
    for name in ('cefr_lexicon', 'lexical_statistics'):
        value['base'][name] = '<resource>'
    for name in ('detector', 'context', 'semantic'):
        for field in ('cache_dir', 'device'):
            value['base'][name][field] = '<runtime>'
    value['context_parameters']['wordnet_directory'] = '<resource>'
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_config(path, *, cache_dir=None, resource_dir=None, nlp_dir=None, device=None):
    """Resolve paths relative to config, validating exact scientific parameters."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if parameter_digest(config) != PARAMETERS_SHA256:
        raise ValueError('Portable final-v2 scientific parameters differ from the published final configuration')
    resolve = lambda value: str((path.parent / value).resolve())
    for name, filename in (('cefr_lexicon', 'cefr.csv'), ('lexical_statistics', 'lexical_statistics.csv')):
        location = (Path(resource_dir).resolve() / filename) if resource_dir else Path(resolve(config['base'][name]))
        if file_hash(location) != config['lexical_sha256'][name]:
            raise ValueError(f'Final-v2 lexical resource checksum mismatch: {location}')
        config['base'][name] = str(location)
    for name in ('detector', 'context', 'semantic'):
        values = config['base'][name]
        values['cache_dir'] = str(Path(cache_dir).resolve()) if cache_dir else resolve(values['cache_dir'])
        if device is not None:
            values['device'] = device
    context = config['context_parameters']
    context['wordnet_directory'] = str(Path(nlp_dir).resolve()) if nlp_dir else resolve(context['wordnet_directory'])
    return config


class _FreshImageState:
    """Invocation-local stage state; never reads previous inference artifacts."""
    def __init__(self):
        self.values = {}

    def read(self, group, stage):
        return self.values.get((group, stage))

    def write(self, group, stage, value):
        self.values[group, stage] = value


def rank_image(image_path, config, *, levels=LEVELS):
    """Run all real components once per image and return requested CEFR views."""
    from ..datasets.research import ExperimentConfig
    from .method import V2Config, SpacyEnglish, WordNetLexicon, V2ContextExtractor
    import numpy as np
    import torch

    levels = tuple(levels)
    if not levels or len(set(levels)) != len(levels) or any(level not in LEVELS for level in levels):
        raise ValueError('Select distinct final-v2 levels from A2, B1, B2')
    base = ExperimentConfig.from_dict(config['base'])
    random.seed(base.random_seed)
    np.random.seed(base.random_seed)
    torch.manual_seed(base.random_seed)
    torch.set_num_threads(config['cpu_threads'])
    pipeline = base.build_pipeline()
    method = V2Config(**config['context_parameters'])
    nlp = SpacyEnglish(method)
    extractor = V2ContextExtractor(nlp, WordNetLexicon(method), method)
    pipeline.scorer.visual.normalizer = nlp
    pipeline.scorer.contextual.normalizer = nlp
    path = Path(image_path).resolve()
    sample = SimpleNamespace(group_id=file_hash(path), image_sha256=file_hash(path), image=path)
    payload, reused = infer_image(sample, pipeline, extractor, _FreshImageState())
    assert not reused
    ranker = WeightedSumRanker(RankingWeights(**config['base']['weights']))
    results = {}
    for level in levels:
        matrix = read_matrix(payload['matrices'][level])
        ranked = ranker.rank_matrix(matrix)
        results[level] = {'candidate_count': len(matrix.rows), 'criterion_matrix': payload['matrices'][level],
                          'full_ranking': to_json_data(ranked), 'top5': to_json_data(top_k(ranked, 5)),
                          'unfilled_top5': max(0, 5 - len(ranked))}
    return {'mode': config['mode'], 'historical_seal_reproduced': False,
            'prior_inference_cache_used': False, 'configuration': config,
            'scientific_parameters_sha256': PARAMETERS_SHA256,
            'image': payload, 'results': results, 'inference': pipeline_inference_metadata(pipeline)}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Portable final Proposed v2 (not historical sealed replay)')
    parser.add_argument('--image', required=True)
    parser.add_argument('--level', choices=LEVELS, help='Default: all A2/B1/B2; shared image inference')
    parser.add_argument('--config', default='configs/proposed_v2.portable.json')
    parser.add_argument('--cache-dir')
    parser.add_argument('--resource-dir')
    parser.add_argument('--nlp-dir')
    parser.add_argument('--device', choices=('cpu', 'auto', 'cuda'), default=None)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, cache_dir=args.cache_dir, resource_dir=args.resource_dir,
                             nlp_dir=args.nlp_dir, device=args.device)
        result = rank_image(args.image, config, levels=(args.level,) if args.level else LEVELS)
        atomic_json(Path(args.output), result)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(2, f'Proposed v2 failed: {exc}\n')
    print('CEFR Rank Word Visual Semantic CEFR Educational Context Final')
    for level, data in result['results'].items():
        for word in data['top5']:
            scores = word['scores']
            print(level, word['rank'], word['word'],
                  *(f'{scores[name]:.9f}' for name in ('visual', 'semantic', 'cefr', 'educational', 'context')),
                  f"{word['final_score']:.9f}")
    return 0
