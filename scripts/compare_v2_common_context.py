"""Compare Context on identical development candidate rows, using cached evidence.

No vision model is loaded, and no reference relevance enters this calculation.
The expanded-pool diagnostics remain separate from this matched-pool comparison.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vocabulary_ranking.v2.development import load_development, DevelopmentGate, stats, corr, write_csv
from vocabulary_ranking.v2.method import V2Config, SpacyEnglish, WordNetLexicon, V2ContextExtractor, V2CandidateGenerator
from vocabulary_ranking.datasets.research import ExperimentConfig
from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.evaluation.checkpoints import digest, file_hash, atomic_json
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.context.extraction import RuleBasedContextExtractor
from vocabulary_ranking.vocabulary.generator import VocabularyCandidateGenerator
from vocabulary_ranking.models import DetectedObject
from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
from vocabulary_ranking.criteria.contextual import ContextualSuitabilityScorer
from vocabulary_ranking.cefr.provider import LocalCEFRProvider
from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiment.v2.development.json')
    args = parser.parse_args()
    path = Path(args.config).resolve()
    config = json.loads(path.read_text())
    if config.get('method_version') != 'v2' or config.get('phase') != 'development':
        raise DataLeakageError('Only v2 development configurations are accepted')
    paths = {key: (path.parent / config[key]).resolve() for key in ('dataset_a', 'split_manifest', 'output_dir')}
    partition = load_development(paths['dataset_a'], paths['split_manifest'])
    gate = DevelopmentGate(partition)
    output = paths['output_dir']
    if output.is_relative_to(Path('results/scientific-coco-sun-v1').resolve()) or 'final_holdout' in str(output):
        raise DataLeakageError('Protected output directory')
    binding = json.loads((output / 'development_evidence/binding.json').read_text())
    chosen = sorted(random.Random(config['random_seed']).sample(sorted(gate.groups), config['development_images']))
    if binding['selected_groups'] != chosen:
        raise DataLeakageError('Cached development image selection mismatch')
    base_dict = dict(config['base'])
    for key in ('cefr_lexicon', 'lexical_statistics'):
        base_dict[key] = str((path.parent / base_dict[key]).resolve())
    base = ExperimentConfig.from_dict(base_dict)
    method = V2Config(**config['v2'])
    nlp, lexicon = SpacyEnglish(method), WordNetLexicon(method)
    if binding['base_config'] != base.to_dict() or binding['v2'] != asdict(method):
        raise DataLeakageError('Cached method configuration mismatch')
    if binding['dataset_sha256'] != file_hash(paths['dataset_a']) or binding['split_sha256'] != file_hash(paths['split_manifest']):
        raise DataLeakageError('Cached dataset/split mismatch')
    if binding['development_ids'] != sorted(gate.ids) or binding['nlp'] != nlp.resource_metadata or binding['wordnet'] != lexicon.metadata:
        raise DataLeakageError('Cached development/NLP resources mismatch')
    for filename, sha in binding['code_sha256'].items():
        if file_hash(filename) != sha:
            raise DataLeakageError('Cached extraction implementation mismatch')
    for filename, sha in binding['lexical_resources_sha256'].items():
        if file_hash(filename) != sha:
            raise DataLeakageError('Cached lexical resource mismatch')
    generators = {'v1': VocabularyCandidateGenerator(), 'v2': V2CandidateGenerator(nlp, lexicon, LocalCEFRProvider(base.cefr_lexicon), LocalLexicalStatisticsProvider(base.lexical_statistics), method)}
    extractors = {'v1': RuleBasedContextExtractor(), 'v2': V2ContextExtractor(nlp, lexicon, method)}
    visual = {'v1': VisualRelevanceScorer(base.visual), 'v2': VisualRelevanceScorer(base.visual, normalizer=nlp)}
    contextual = {'v1': ContextualSuitabilityScorer(base.contextual), 'v2': ContextualSuitabilityScorer(base.contextual, normalizer=nlp)}
    samples = {s.group_id: s for s in partition.samples}
    arrays = {v: {key: [] for key in ('context', 'visual', 'semantic')} for v in ('v1', 'v2')}
    for group in binding['selected_groups']:
        sample = samples[group]
        gate.check(sample)
        image_sha = file_hash(sample.image)
        if image_sha != sample.image_sha256:
            raise DataLeakageError('Development image changed')
        key = {'binding': digest(binding), 'group': group, 'image_sha256': image_sha}
        document = json.loads((output / 'development_evidence' / (digest(key) + '.json')).read_text())
        payload = document['payload']
        if document['key'] != key or document['payload_hash'] != digest(payload):
            raise DataLeakageError('Incomplete/corrupted development cache')
        objects = [DetectedObject(**{**o, 'bbox': tuple(o['bbox'])}) for o in payload['objects']]
        caption = CaptionResult(**payload['caption'])
        contexts = {v: extractors[v].extract(caption, objects) for v in arrays}
        pools = {v: {c.word: c for c in generators[v].generate(objects, contexts[v])} for v in arrays}
        for word in sorted(set(pools['v1']) & set(pools['v2'])):
            for v in arrays:
                candidate = pools[v][word]
                arrays[v]['context'].append(contextual[v].evaluate(candidate, objects, contexts[v]).final_score)
                arrays[v]['visual'].append(visual[v].evaluate(candidate, objects).final_score)
                arrays[v]['semantic'].append(payload['semantic'][word])
    rows = [{'version': v, 'n_images': len(binding['selected_groups']), 'context_scores': stats(a['context']),
             'context_visual_pearson': corr(a['context'], a['visual']),
             'context_semantic_pearson': corr(a['context'], a['semantic'])} for v, a in arrays.items()]
    write_csv(output / 'context_common_candidate_comparison.csv', rows)
    atomic_json(output / 'context_common_candidate_comparison.json', {
        'scope': 'development only; same image/word rows, physical images counted once',
        'binding_hash': digest(binding), 'rows': rows, 'no_reference_input': True,
        'script_sha256': file_hash(__file__)})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
