"""One-time confirmatory evaluation of the sealed holdout; no tuning API.

Inference accepts paths and model-generated evidence only. Independent references
are used exclusively after every physical image has a completed checkpoint.
The two context views reproduce the explicitly frozen development architecture.
"""
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from importlib.metadata import version

import numpy as np

from ..datasets.schema import DataLeakageError
from ..evaluation.checkpoints import atomic_json, digest, file_hash, matrix_payload, read_matrix
from ..evaluation.experiments import _plain
from ..models import DetectedObject, CEFRLevel
from .final_freeze import SEAL

CONFIG_SHA = '040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
OUTPUT = 'results/scientific-coco-v2-final-holdout'
LEVELS = ('A2', 'B1', 'B2')


def verify_frozen(config_path, record_path, expected_sha256):
    from .final_freeze import load_for_final_evaluation
    frozen=load_for_final_evaluation(config_path,record_path,expected_sha256)
    for package,expected in frozen.to_dict()['runtime']['optimization_packages'].items():
        if version(package)!=expected:
            raise DataLeakageError('Frozen dependency version drift: '+package)
    return frozen


def now():
    return datetime.now(timezone.utc).isoformat()


def comparisons(weights):
    """Existing four pure baselines and M1–M5; no holdout-based selection.

    Nested ablation weights are the frozen weights restricted to the prefix,
    renormalized. Thus M3=M4=M5 exactly when Educational and Context are zero.
    Pure baselines retain their existing alphabetical-only tie rule.
    Context-only is omitted: it is not an existing registered baseline.
    """
    from .validation import CRITERIA
    result = {'proposed': (np.array([weights[c] for c in CRITERIA]), False)}
    for i, name in enumerate(CRITERIA[:4]):
        result[name] = (np.eye(5)[i], True)
    for n in range(1, 6):
        w = np.array([weights[c] if i < n else 0.0 for i, c in enumerate(CRITERIA)])
        if w.sum() <= 0:
            raise DataLeakageError('Undefined zero-mass predefined ablation')
        result[f'M{n}'] = (w / w.sum(), False)
    return result


class ImageCheckpoints:
    """Atomic stage/image records; malformed or mismatched records fail closed."""
    def __init__(self, root, binding, *, resume=False):
        self.root = Path(root)
        path = self.root / 'binding.json'
        if path.exists():
            if not resume or json.loads(path.read_text()) != binding:
                raise DataLeakageError('Existing evaluation requires matching --resume binding')
        else:
            if resume or self.root.exists() and any(self.root.iterdir()):
                raise DataLeakageError('Missing checkpoint binding; refusing orphaned resume')
            atomic_json(path, binding)
        self.binding_hash = digest(binding)

    def path(self, group, stage):
        return self.root / 'images' / digest(group) / (stage + '.json')

    def read(self, group, stage):
        path = self.path(group, stage)
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if (record.get('binding_hash') != self.binding_hash or record.get('group_id') != group
                or record.get('stage') != stage or record.get('payload_hash') != digest(record['payload'])):
            raise DataLeakageError('Checkpoint identity/content mismatch: ' + str(path))
        return record['payload']

    def write(self, group, stage, payload):
        atomic_json(self.path(group, stage), {'binding_hash': self.binding_hash,
            'group_id': group, 'stage': stage, 'payload': payload, 'payload_hash': digest(payload)})


def infer_image(sample, pipeline, extractor, checkpoints):
    """Exactly one completed image unit, three levels; no reference argument.

    Each successful heavy stage is persisted separately. An interruption within
    a not-yet-published stage may repeat that stage, never a completed stage.
    """
    from ..context.captioning import CaptionResult
    from ..context.extraction import RuleBasedContextExtractor
    group = sample.group_id
    completed = checkpoints.read(group, 'complete')
    if completed is not None:
        validate_completed(completed, sample)
        return completed, True
    image = pipeline.preprocessor.preprocess(sample.image)
    try:
        raw_objects = checkpoints.read(group, 'objects')
        if raw_objects is None:
            raw_objects = _plain(pipeline.detector.detect(image))
            checkpoints.write(group, 'objects', raw_objects)
        objects = [DetectedObject(**o) for o in raw_objects]
        caption_data = checkpoints.read(group, 'caption')
        if caption_data is None:
            caption_data = asdict(pipeline.context_analyzer.backend.generate(image))
            checkpoints.write(group, 'caption', caption_data)
        caption = CaptionResult(**caption_data)
        candidate_context = RuleBasedContextExtractor().extract(caption, objects)
        context = extractor.extract(caption, objects)
        candidates = pipeline.generator.generate(objects, candidate_context)
        matrices = {}
        for level in LEVELS:
            payload = checkpoints.read(group, level)
            if payload is None:
                raw = pipeline.scorer.evaluate(image, objects, context, candidates, CEFRLevel(level))
                payload = matrix_payload(pipeline.normalizer.transform(raw))
                read_matrix(payload)
                checkpoints.write(group, level, payload)
            matrices[level] = payload
        completed = {'group_id': group, 'image_sha256': sample.image_sha256,
            'image_path': str(sample.image.resolve()), 'objects': raw_objects,
            'caption': caption_data, 'candidate_context': _plain(candidate_context),
            'context': _plain(context), 'matrices': matrices}
        validate_completed(completed, sample)
        checkpoints.write(group, 'complete', completed)
        return completed, False
    finally:
        image.rgb.close()


def validate_completed(payload, sample):
    if (payload['group_id'] != sample.group_id or payload['image_sha256'] != sample.image_sha256
            or payload['image_path'] != str(sample.image.resolve()) or set(payload['matrices']) != set(LEVELS)):
        raise DataLeakageError('Completed image identity/levels differ')
    candidates = None
    for level, data in payload['matrices'].items():
        matrix = read_matrix(data)
        if matrix.target_level.value != level or matrix.image_source.resolve() != sample.image.resolve():
            raise DataLeakageError('Completed criterion matrix identity differs')
        words = [r.candidate.word for r in matrix.rows]
        if len(words) != len(set(words)) or candidates is not None and words != candidates:
            raise DataLeakageError('Candidate set differs across levels or contains duplicates')
        candidates = words
        scores = np.asarray(matrix.as_values(normalized=True), float)
        if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise DataLeakageError('Nonfinite/out-of-bounds scores')


def integrity_gate(config_path, record_path, holdout, *, expected_config=CONFIG_SHA, expected_manifest=SEAL):
    """Verify method before opening holdout, then all sealed images and groups."""
    from ..datasets.holdout import verify_holdout
    from ..datasets.loading import load_dataset
    import ijson
    frozen = verify_frozen(config_path, record_path, expected_config)
    holdout = Path(holdout).resolve()
    if file_hash(holdout / 'manifest.json') != expected_manifest:
        raise DataLeakageError('Trusted holdout manifest seal mismatch')
    manifest = verify_holdout(holdout, verify_images=True)
    if manifest['number_of_physical_images'] != 2000 or manifest['number_of_samples'] != 6000:
        raise DataLeakageError('Final protocol requires exactly 2000 images / 6000 samples')
    dataset = load_dataset(holdout / 'final_holdout.json')
    groups = defaultdict(list)
    for s in dataset.samples:
        groups[s.group_id].append(s)
    if len(groups) != 2000 or len(dataset.samples) != 6000:
        raise DataLeakageError('Unexpected actual holdout size')
    paths = set(); hashes = set(); ids = set()
    for group, rows in groups.items():
        if sorted(s.target_level.value for s in rows) != list(LEVELS):
            raise DataLeakageError('Incomplete/duplicate CEFR group')
        if len({str(s.image.resolve()) for s in rows}) != 1 or len({s.image_sha256 for s in rows}) != 1:
            raise DataLeakageError('Physical image group mismatch')
        paths.add(str(rows[0].image.resolve())); hashes.add(rows[0].image_sha256)
        ids.update(s.sample_id for s in rows)
    if len(paths) != 2000 or len(hashes) != 2000 or len(ids) != 6000:
        raise DataLeakageError('Duplicate physical images/hashes/sample IDs')
    # Only prior membership/hash fields are consulted; no prior model outcomes.
    for path in manifest['v1_dataset_sha256']:
        with Path(path).open('rb') as stream:
            for row in ijson.items(stream, 'samples.item', use_float=True):
                if row['image_sha256'] in hashes or row['group_id'] in groups or row['sample_id'] in ids:
                    raise DataLeakageError('Overlap with original Dataset A/B')
    return frozen, dataset, groups, manifest


def protected_inventory():
    """Snapshot existing scientific artifacts without reading their outcomes."""
    roots = [Path('results/scientific-coco-sun-v1'), Path('results/scientific-coco-v2-development'),
             Path('data/final_holdout_v2')]
    files = [p for root in roots for p in root.rglob('*') if p.is_file()]
    files += [Path('configs/experiment.v2.final.json'), Path('configs/experiment.v2.final.sha256')]
    return {str(p): file_hash(p) for p in sorted(files)}


def run(*, resume=False, output=OUTPUT, config_path='configs/experiment.v2.final.json',
        record_path='results/scientific-coco-v2-development/final_freeze/freeze_record.json',
        holdout='data/final_holdout_v2'):
    """A closed confirmatory lifecycle; no tuning/selection components imported."""
    from ..datasets.research import ExperimentConfig
    from .method import V2Config, SpacyEnglish, WordNetLexicon, V2ContextExtractor
    from ..inference.runtime import pipeline_inference_metadata
    output = Path(output).resolve()
    if output != Path(OUTPUT).resolve():
        raise DataLeakageError('One-time final evaluation uses a single fixed output directory')
    if (output / 'COMPLETE.json').exists():
        raise DataLeakageError('Final evaluation already complete; use reconstruction verification, never repeat inference')
    if output.exists() and not resume:
        raise DataLeakageError('Existing final evaluation requires --resume')
    if not resume:
        # Fail closed on an earlier result under a differently named holdout directory.
        for directory in Path('results').glob('*holdout*'):
            if any(directory.glob('**/*metrics*.csv')) or any(directory.glob('**/COMPLETE.json')):
                raise DataLeakageError('Existing holdout performance artifacts: ' + str(directory))
    print('Integrity gate: verifying frozen resources, sealed images, grouping and overlap', flush=True)
    frozen, dataset, groups, manifest = integrity_gate(config_path, record_path, holdout)
    config = frozen.to_dict()
    binding = {'config_sha256': CONFIG_SHA, 'manifest_sha256': SEAL,
        'canonical_configuration_hash': frozen.configuration_hash,
        'models': config['model_identities_revisions_hashes'],
        'preprocessing': config['preprocessing_version'], 'resources': config['lexical_resource_sha256'],
        'dataset_sha256': file_hash(Path(holdout) / 'final_holdout.json'),
        'evaluation_code': {str(p): file_hash(p) for p in (Path(__file__), Path('scripts/evaluate_v2_final.py'),
            Path('src/vocabulary_ranking/v2/validation.py'), Path('src/vocabulary_ranking/evaluation/metrics.py'),
            Path('src/vocabulary_ranking/evaluation/diagnostics.py'))},
        'evaluation_protocol': {'methods': {m: {'weights': w.tolist(), 'baseline_ties': b}
            for m, (w,b) in comparisons(config['weights']).items()},
            'bootstrap': config['evaluation'], 'cpu_threads': 2, 'qualitative_seed': 42, 'qualitative_images_per_tertile': 20,
            'strongest_baseline_rule': 'highest observed NDCG among four predefined baselines; descriptive winner, simultaneous Bonferroni bootstrap CIs for comparisons'},
        'seed': config['random_seeds'], 'image_hashes': {g: rows[0].image_sha256 for g,rows in groups.items()}}
    checkpoints = ImageCheckpoints(output, binding, resume=resume)
    inventory_path = output / 'protected_inventory.json'
    if inventory_path.exists():
        protected = json.loads(inventory_path.read_text())
        if any(file_hash(p) != sha for p,sha in protected.items()):
            raise DataLeakageError('Protected scientific artifact changed')
    else:
        protected = protected_inventory(); atomic_json(inventory_path, protected)
    state_path = output / 'evaluation_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'started_at': now(), 'history': []}
    reusable = sum(checkpoints.read(g, 'complete') is not None for g in groups)
    state['history'].append({'timestamp': now(), 'resume': resume, 'reused_images': reusable, 'remaining_images': 2000-reusable})
    state['status'] = 'integrity_passed_inference_pending'
    atomic_json(state_path, state)
    print(f'Integrity passed: 2000 images / 6000 samples; reusable={reusable}; remaining={2000-reusable}', flush=True)
    base = ExperimentConfig.from_dict(config['base'])
    pipeline = base.build_pipeline()
    method = V2Config(**config['context_parameters'])
    nlp = SpacyEnglish(method); lexicon = WordNetLexicon(method)
    extractor = V2ContextExtractor(nlp, lexicon, method)
    pipeline.scorer.visual.normalizer = nlp
    pipeline.scorer.contextual.normalizer = nlp
    import torch
    # Same CPU thread budget as the completed development evidence collection.
    torch.set_num_threads(2)
    torch.manual_seed(base.random_seed)
    np.random.seed(base.random_seed)
    # Keep the recorded CPU execution; model parameters/config are never overridden.
    for component in (pipeline.detector, pipeline.context_analyzer.backend, pipeline.scorer.semantic.backend):
        component.load()
    runtime = pipeline_inference_metadata(pipeline)
    if any(getattr(c, '_device', None) != 'cpu' for c in (pipeline.detector, pipeline.context_analyzer.backend, pipeline.scorer.semantic.backend)):
        raise DataLeakageError('Frozen evaluation requires recorded CPU device')
    atomic_json(output / 'runtime.json', runtime)
    state['status'] = 'inference_running'; atomic_json(state_path, state)
    for index, (group, rows) in enumerate(sorted(groups.items()), 1):
        try:
            if file_hash(rows[0].image) != rows[0].image_sha256:
                raise DataLeakageError('Holdout image bytes changed')
            _, reused = infer_image(rows[0], pipeline, extractor, checkpoints)
        except Exception as exc:
            state['status'] = 'interrupted'; state['failure'] = {'group_id':group,
                'sample_ids':[s.sample_id for s in rows], 'image':str(rows[0].image.resolve()),
                'exception':repr(exc), 'timestamp':now()}
            atomic_json(state_path, state)
            raise
        print(f'Image {index}/2000 {group}: {"reused" if reused else "completed"}', flush=True)
        state['completed_images'] = index; atomic_json(state_path, state)
    # All inference complete before metric/qualitative use of references.
    state['status'] = 'reporting'; atomic_json(state_path, state)
    summarize(output, config, dataset.samples, checkpoints)
    verify_frozen(config_path, record_path, CONFIG_SHA)
    if file_hash(Path(holdout) / 'manifest.json') != SEAL or any(file_hash(p) != sha for p,sha in protected.items()):
        raise DataLeakageError('Protected artifacts changed during final evaluation')
    metadata = {**binding, 'started_at':state['started_at'], 'ended_at':now(), 'device':'cpu',
        'resume_history':state['history'], 'n_images':2000, 'n_samples':6000,
        'holdout_opened_only_after_freeze':True, 'method_parameters_changed':False,
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'runtime':runtime, 'freeze_record_sha256':file_hash(record_path),
        'metric_implementation_sha256':file_hash('src/vocabulary_ranking/evaluation/metrics.py')}
    atomic_json(output / 'evaluation_metadata.json', metadata)
    state['status'] = 'complete'; state['ended_at'] = metadata['ended_at']; atomic_json(state_path, state)
    atomic_json(output / 'COMPLETE.json', {'config_sha256':CONFIG_SHA, 'manifest_sha256':SEAL,
        'completed_at':now(), 'artifacts':{str(p.relative_to(output)):file_hash(p) for p in output.iterdir()
            if p.is_file() and p.name != 'COMPLETE.json'}})
    print('Final blind evaluation complete; no further tuning is permitted.', flush=True)


def verify_results():
    """Rebuild CSVs from completed evidence; no models, no second inference run."""
    import tempfile
    output=Path(OUTPUT)
    completion=json.loads((output/'COMPLETE.json').read_text())
    if completion['config_sha256']!=CONFIG_SHA or completion['manifest_sha256']!=SEAL:
        raise DataLeakageError('Completed evaluation identity differs')
    for filename,sha in completion['artifacts'].items():
        if file_hash(output/filename)!=sha:raise DataLeakageError('Completed report artifact changed: '+filename)
    frozen,dataset,groups,_=integrity_gate('configs/experiment.v2.final.json',
        'results/scientific-coco-v2-development/final_freeze/freeze_record.json','data/final_holdout_v2')
    binding=json.loads((output/'binding.json').read_text())
    for filename,sha in binding['evaluation_code'].items():
        if file_hash(filename)!=sha:raise DataLeakageError('Evaluation implementation changed')
    checkpoints=ImageCheckpoints(output,binding,resume=True)
    if len(list((output/'images').glob('*/complete.json')))!=2000:
        raise DataLeakageError('Expected exactly 2000 completed inference units')
    for g,rows in groups.items():
        completed=checkpoints.read(g,'complete')
        if completed is None:raise DataLeakageError('Missing completed image')
        validate_completed(completed,rows[0])
    protected=json.loads((output/'protected_inventory.json').read_text())
    if any(file_hash(p)!=sha for p,sha in protected.items()):raise DataLeakageError('Protected scientific artifact changed')
    with tempfile.TemporaryDirectory(prefix='vocabulary-final-reconstruction-') as directory:
        rebuilt=Path(directory)
        summarize(rebuilt,frozen.to_dict(),dataset.samples,checkpoints)
        for path in rebuilt.glob('*.csv'):
            if file_hash(path)!=file_hash(output/path.name):
                raise DataLeakageError('Deterministic metric reconstruction differs: '+path.name)
    print('Verified 2000 completed images, 6000 samples, all deterministic CSVs, protected hashes and unchanged frozen method.')


def summarize(output, config, samples, checkpoints):
    """Reconstruct every metric from saved evidence and immutable references."""
    from .validation import RankingTable, METRICS, image_cluster_means, clustered_bootstrap
    from .development import write_csv
    from ..evaluation.metrics import precision_at_k, recall_at_k, f1_at_k, ndcg_at_k, average_precision
    from ..evaluation.diagnostics import retrieval_counts, describe, aggregate_counts, qualitative_selection, annotation_units, error_category
    from ..vocabulary.normalization import EnglishLexicalNormalizer
    records=[]; matrices=[]; evidence={}
    for sample in samples:
        unit = evidence.get(sample.group_id)
        if unit is None:
            unit=checkpoints.read(sample.group_id,'complete')
            if unit is None:raise DataLeakageError('Missing completed physical image')
            validate_completed(unit,sample); evidence[sample.group_id]=unit
        data=unit['matrices'][sample.target_level.value]; matrix=read_matrix(data); matrices.append(data)
        records.append({'words':[r.candidate.word for r in matrix.rows], 'scores':matrix.as_values(normalized=True)})
    table=RankingTable.from_records(records,samples,5)
    methods=comparisons(config['weights']); arrays={}; predictions={}; summaries=[]; level_summaries=[]; per_sample=[]
    seed=config['evaluation']['bootstrap_seed']; repeats=config['evaluation']['bootstrap_resamples']
    for name,(weights,baseline) in methods.items():
        values=table.metrics(weights,baseline=baseline,k=5); arrays[name]=values
        order=table.orders(weights,baseline=baseline); rankings=[]
        for i,sample in enumerate(samples):
            words=[table.words[i][j] for j in order[i,:table.counts[i]]]; rankings.append(words)
            # Independent scalar reconstruction checks all samples/all methods.
            scalar=np.array([precision_at_k(words,sample.reference_relevance,5),recall_at_k(words,sample.reference_relevance,5),
                f1_at_k(words,sample.reference_relevance,5),ndcg_at_k(words,sample.reference_relevance,5),average_precision(words,sample.reference_relevance)])
            if not np.allclose(scalar,values[i],rtol=0,atol=1e-12):raise DataLeakageError('Saved-evidence metric reconstruction differs')
            per_sample.append({'sample_id':sample.sample_id,'image_id':sample.group_id,'target_level':sample.target_level.value,
                'ranking_method':name,**dict(zip(METRICS,values[i].tolist())),'top5':words[:5], 'full_ranking':words})
        predictions[name]=rankings
        _,image_values=image_cluster_means(samples,values); ci=clustered_bootstrap(image_values,seed,repeats)
        for j,metric in enumerate(METRICS):
            summaries.append({'ranking_method':name,'metric':metric,'mean':float(values[:,j].mean()),'std':float(values[:,j].std()),
                'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'n_images':len(evidence),'n_samples':len(samples),'K':5,'weights':weights.tolist()})
        for level in LEVELS:
            ids=[i for i,s in enumerate(samples) if s.target_level.value==level]
            ci=clustered_bootstrap(values[ids],seed,repeats)
            for j,metric in enumerate(METRICS):
                level_summaries.append({'target_level':level,'ranking_method':name,'metric':metric,
                    'mean':float(values[ids,j].mean()),'std':float(values[ids,j].std()),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'n_images':len(ids)})
    write_csv(output/'per_sample_results.csv',per_sample)
    write_csv(output/'final_metrics.csv',[r for r in summaries if r['ranking_method']=='proposed'])
    write_csv(output/'metrics_by_level.csv',level_summaries)
    write_csv(output/'baselines.csv',[r for r in summaries if r['ranking_method'] in ('visual','semantic','cefr','educational')])
    write_csv(output/'ablations.csv',[r for r in summaries if r['ranking_method'].startswith('M')])
    paired=[]
    strongest=max(('visual','semantic','cefr','educational'),key=lambda m:float(arrays[m][:,3].mean()))
    for baseline in ('visual','semantic','cefr','educational'):
        _,deltas=image_cluster_means(samples,arrays['proposed']-arrays[baseline])
        ci=clustered_bootstrap(deltas,seed,repeats)
        adjusted=clustered_bootstrap(deltas,seed,repeats,alpha=.05/4)
        for j,metric in enumerate(METRICS):
            paired.append({'baseline':baseline,'metric':metric,'mean_difference':float(deltas[:,j].mean()),
                'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'ci_excludes_zero':bool(ci[0,j]>0 or ci[1,j]<0),
                'simultaneous_ci_low':float(adjusted[0,j]),'simultaneous_ci_high':float(adjusted[1,j]),
                'strongest_observed_predefined_baseline':baseline==strongest})
    write_csv(output/'paired_comparisons.csv',paired)
    states=[]; normalizer=EnglishLexicalNormalizer(); taxonomy=[]
    for i,s in enumerate(samples):
        counts=retrieval_counts(predictions['proposed'][i],s.reference_relevance,records[i]['words'],5)
        by_word={r['candidate']['word']:r for r in matrices[i]['rows']}
        state={'scenario':'internal_test','sample':_plain(s),'counts':counts,'by_word':by_word,
            'metrics':{m:dict(zip(('precision','recall','f1','ndcg','average_precision'),arrays[m][i].tolist())) for m in methods},
            'rankings':{m:predictions[m][i] for m in methods}}
        states.append(state)
        objects,caption_words=annotation_units(_plain(s),normalizer)
        for kind in ('FP','FN'):
            for word in counts[kind]:
                category,flags=error_category(word,kind,state,objects,caption_words)
                taxonomy.append({'sample_id':s.sample_id,'target_level':s.target_level.value,'word':word,'kind':kind,'category':category,'flags':flags})
    write_csv(output/'error_taxonomy.csv',taxonomy)
    count_rows=[];reference_rows=[];candidate_rows=[]
    for level in ('macro',*LEVELS):
        subset=states if level=='macro' else [s for s in states if s['sample']['target_level']==level]
        count_rows.append({'target_level':level,**aggregate_counts(subset)})
        c=[s['counts'] for s in subset];ceiling=float(np.mean([x['oracle_recall_at_k'] for x in c]));achieved=float(np.mean([s['metrics']['proposed']['recall'] for s in subset]))
        reference_rows.append({'target_level':level,**describe([x['reference_size'] for x in c]),
            'empty_reference_rate':float(np.mean([x['reference_size']==0 for x in c])),
            'reference_size_recall_ceiling':float(np.mean([x['max_recall_at_k'] for x in c])),
            'candidate_conditioned_recall_ceiling':ceiling,'achieved_recall':achieved,'achieved_over_ceiling':achieved/ceiling if ceiling else 0})
        candidate_rows.append({'target_level':level,**describe([x['candidate_count'] for x in c]),
            'empty_candidate_rate':float(np.mean([x['candidate_count']==0 for x in c])),
            'mean_generated_relevant':float(np.mean([x['generated_relevant'] for x in c])),
            'unknown_cefr_rate':float(np.mean([r['missing_data']['cefr'] for i,s in enumerate(samples) if level=='macro' or s.target_level.value==level for r in matrices[i]['rows']])) if any(m['rows'] for m in matrices) else 0,
            'unknown_frequency_rate':float(np.mean([r['missing_data']['frequency'] for i,s in enumerate(samples) if level=='macro' or s.target_level.value==level for r in matrices[i]['rows']])) if any(m['rows'] for m in matrices) else 0})
    write_csv(output/'tp_fp_fn.csv',count_rows);write_csv(output/'reference_statistics.csv',reference_rows);write_csv(output/'candidate_statistics.csv',candidate_rows)
    selected=qualitative_selection(states,seed=42,per_band=min(20,len(evidence)//3));examples=[]
    for state in states:
        s=state['sample'];group=s['group_id']
        if group not in selected:continue
        words=state['rankings']['proposed'][:5];rows=state['by_word']
        details=[{'word':w,'scores':rows[w]['normalized_scores'],
            'final_score':sum(rows[w]['normalized_scores'][c]*config['weights'][c] for c in config['criteria'])} for w in words]
        examples.append({'image_id':group,'sample_id':s['sample_id'],'target_level':s['target_level'],'band':selected[group],
            'reference_vocabulary':s['reference_vocabulary'],'top5':words,'TP':state['counts']['TP'],
            'FP':state['counts']['FP'],'FN':state['counts']['FN'],'scores':details,'ndcg':state['metrics']['proposed']['ndcg']})
    write_csv(output/'error_examples.csv',examples)
    assert np.array_equal(arrays['M3'],arrays['M4']) and np.array_equal(arrays['M4'],arrays['M5'])
    figures(output,summaries,count_rows,states)
    report(output,config,summaries,level_summaries,paired,count_rows,reference_rows,candidate_rows,strongest,taxonomy)


def figures(output, summaries, counts, states):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=output/'figures';directory.mkdir(exist_ok=True)
    def bars(names,values,title,filename):
        fig,ax=plt.subplots(figsize=(8,4));ax.bar(names,values);ax.set_title(title);fig.tight_layout();fig.savefig(directory/filename,dpi=160);plt.close(fig)
    proposed=[r for r in summaries if r['ranking_method']=='proposed']
    bars([r['metric'] for r in proposed],[r['mean'] for r in proposed],'Frozen final holdout — macro metrics','final_metrics.png')
    rows=[r for r in summaries if r['metric']=='ndcg' and r['ranking_method'] in ('proposed','visual','semantic','cefr','educational')]
    bars([r['ranking_method'] for r in rows],[r['mean'] for r in rows],'Predefined methods — NDCG@5','baseline_comparison.png')
    rows=[r for r in summaries if r['metric']=='ndcg' and r['ranking_method'].startswith('M')]
    bars([r['ranking_method'] for r in rows],[r['mean'] for r in rows],'Frozen nested ablations — NDCG@5','ablation_ndcg.png')
    c=counts[0];a=np.array([[c['tp'],c['fn']],[c['fp'],c['tn_conditional']]])
    fig,ax=plt.subplots(figsize=(6,5));ax.imshow(a,cmap='Blues');ax.set_xticks([0,1],['Retrieved','Not retrieved']);ax.set_yticks([0,1],['Reference relevant','Not reference relevant'])
    for (i,j),v in np.ndenumerate(a):ax.text(j,i,str(v),ha='center',va='center')
    ax.set_title('Local candidate ∪ reference relevance counts\nTN conditional; not multiclass classification');fig.tight_layout();fig.savefig(directory/'confusion_matrix.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots();x=np.arange(3)
    for j,k in enumerate(('tp','fp','fn')):ax.bar(x+(j-1)*.25,[r[k] for r in counts[1:]],.25,label=k.upper())
    ax.set_xticks(x,LEVELS);ax.legend();ax.set_title('Relevance counts by target level');fig.tight_layout();fig.savefig(directory/'tp_fp_fn_by_level.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots();ax.hist([s['counts']['reference_size'] for s in states],bins=30);ax.set_xlabel('Positive reference words per image/level');ax.set_ylabel('Samples');fig.tight_layout();fig.savefig(directory/'reference_size_distribution.png',dpi=160);plt.close(fig)


def report(output,config,summaries,levels,paired,counts,refs,candidates,strongest,taxonomy):
    from collections import Counter
    lines=['# One-time final blind holdout evaluation','',
        '**THE FINAL HOLDOUT WAS OPENED ONLY AFTER THE METHOD WAS FROZEN.**','',
        'Evaluation-only: 2,000 unique COCO train2017 physical images; 6,000 A2/B1/B2 samples. No parameter/reference/selection changes. Real pinned YOLO/BLIP/CLIP CPU inference. Independent sealed official-annotation references.','',
        f'Config SHA-256: `{CONFIG_SHA}`. Manifest SHA-256: `{SEAL}`.','',
        '## Final macro metrics','', '| Metric | Mean | Image-cluster bootstrap 95% CI |','|---|---:|---|']
    for r in summaries:
        if r['ranking_method']=='proposed':lines.append(f"| {r['metric']} | {r['mean']:.8f} | [{r['ci95_low']:.8f}, {r['ci95_high']:.8f}] |")
    lines+=['','## Results by target level','', '| Level | Metric | Mean | 95% CI |','|---|---|---:|---|']
    for r in levels:
        if r['ranking_method']=='proposed':lines.append(f"| {r['target_level']} | {r['metric']} | {r['mean']:.8f} | [{r['ci95_low']:.8f}, {r['ci95_high']:.8f}] |")
    lines+=['','## Predefined baselines and nested ablations','', '| Method | Metric | Mean |','|---|---|---:|']
    for r in summaries:
        if r['ranking_method']!='proposed':lines.append(f"| {r['ranking_method']} | {r['metric']} | {r['mean']:.8f} |")
    lines+=['',f'Strongest observed predefined pure baseline by NDCG@5: **{strongest}**. This descriptive comparison never changes the method.','',
        'Four baseline comparisons have ordinary paired 95% CIs and Bonferroni simultaneous CIs; descriptive winner selection does not authorize tuning. Secondary metrics are descriptive.','',
        '| Metric | Proposed − strongest | Paired 95% CI | Simultaneous CI |','|---|---:|---|---|']
    for r in paired:
        if r['baseline']==strongest:lines.append(f"| {r['metric']} | {r['mean_difference']:.8f} | [{r['ci95_low']:.8f}, {r['ci95_high']:.8f}] | [{r['simultaneous_ci_low']:.8f}, {r['simultaneous_ci_high']:.8f}] |")
    difference=next(r for r in paired if r['baseline']==strongest and r['metric']=='ndcg')
    lines+=['', 'Evidence supports a positive NDCG difference against the strongest observed baseline.' if difference['simultaneous_ci_low']>0 else 'Positive superiority against the strongest baseline is not supported by the simultaneous NDCG interval.', '',
        '## Zero weights and interpretation','',f"Frozen weights: `{json.dumps(config['weights'],sort_keys=True)}`.",
        'Educational and Context are computed and saved but contribute exactly zero to final aggregation. M3=M4=M5, so this final experiment cannot demonstrate incremental benefit from those two criteria. M1–M5 use frozen restricted/renormalized weights; M1 weighted tie handling may differ from the pure Visual baseline. Context-only is omitted because the existing registered baseline protocol has no such strategy.','',
        '## Relevance counts, reference ceilings and errors','',f'Counts (conditional local-universe TN; not multiclass classification): `{json.dumps(counts)}`.','',
        f'Reference statistics and recall ceilings: `{json.dumps(refs)}`.','',f'Candidate statistics: `{json.dumps(candidates)}`.','',
        f'Mechanical error categories: `{json.dumps(dict(Counter(r["kind"]+":"+r["category"] for r in taxonomy)))}`.','',
        'Qualitative examples use fixed seed 42 and physical-image NDCG tertiles. Model-supported words missing from the automatic reference remain objective FP; their plausibility requires human review, never relabeling here.','',
        '## Development consistency and limitations','']
    final=next(r for r in summaries if r['ranking_method']=='proposed' and r['metric']=='ndcg')
    lines += [f"Development OOF NDCG@5 was 0.42439448 (95% CI [0.41708776, 0.43192092]); final is {final['mean']:.8f}, descriptive difference {final['mean']-.4243944835700093:+.8f}. Independent image sets; not a paired consistency test. Architecture was selected on development, so its development estimate is not independent model-selection validation.", '',
        'This is a confirmatory COCO holdout evaluation, not new SUN cross-domain evidence. Automatic annotations are incomplete and resource/CEFR-filtered; absent-reference FP are not proof a word is pedagogically wrong. Macro recall is bounded by reference size and candidate coverage. Percentile image-cluster CIs quantify image-sampling uncertainty conditional on fixed models, weights and references; they do not quantify annotation or model-selection uncertainty. MAP uses full ranking, other metrics use K=5.','',
        'All saved metrics were independently reconstructed with scalar metric functions from completed evidence; all scores finite/bounded. No final outcome authorizes changing parameters. All required CSVs and six figures are in this directory; full five-criterion breakdowns are in images/<group digest>/complete.json.']
    (output/'FINAL_HOLDOUT_REPORT.md').write_text('\n'.join(lines)+'\n')
