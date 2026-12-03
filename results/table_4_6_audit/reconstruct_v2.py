"""Retrospective table-only reconstruction; default NEVER runs YOLO/BLIP/CLIP.

--allow-yolo explicitly permits recovery of missing geometry on the 13 original
internal-test images. BLIP and CLIP are never instantiated. This is not a blind
test or a new method-selection experiment. No protected artifacts are modified.
"""
import argparse
import csv
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.evaluation.checkpoints import atomic_json,digest,file_hash,read_matrix
from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.v2.final_freeze import load_for_final_evaluation
from vocabulary_ranking.v2.method import SpacyEnglish,V2Config
from vocabulary_ranking.vocabulary.normalization import EnglishLexicalNormalizer

SHA='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
OUT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-yolo',action='store_true',help='Explicitly run only pinned YOLO on missing internal-test images')
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:raise ValueError('Run from the repository root')
    config=load_for_final_evaluation('configs/experiment.v2.final.json',
        'results/scientific-coco-v2-development/final_freeze/freeze_record.json',SHA).to_dict()
    from importlib.metadata import version
    for package,expected in config['runtime']['optimization_packages'].items():
        if version(package)!=expected:raise DataLeakageError('Frozen dependency drift: '+package)
    old=json.loads(Path('results/scientific-coco-sun-v1/final/config.json').read_text())['experiment_config']
    if {k:v for k,v in old.items() if k!='weights'}!={k:v for k,v in config['base'].items() if k!='weights'}:
        raise DataLeakageError('Active scorer/model settings differ beyond final weights')
    split=json.loads(Path('data/splits/dataset_a_split.json').read_text());expected_ids=set(split['internal_test'])
    import ijson
    references={}
    with Path('data/dataset_a.json').open('rb') as stream:
        for sample in ijson.items(stream,'samples.item',use_float=True):
            if sample['sample_id'] in expected_ids:references[sample['sample_id']]=sample
    assert set(references)==expected_ids and len(expected_ids)==3000
    cache_root=Path('results/scientific-coco-sun-v1/checkpoints')
    binding=json.loads((cache_root/'metadata.json').read_text());binding_hash=digest(binding)
    dataset_sha=file_hash('data/dataset_a.json')
    if (dataset_sha!=binding['dataset_files'][str((ROOT/'data/dataset_a.json').resolve())]
            or dataset_sha!=config['development_binding']['original_development_dataset_sha256']):
        raise DataLeakageError('Independent reference dataset changed')
    if binding['split_manifest_sha256']!=file_hash('data/splits/dataset_a_split.json'):
        raise DataLeakageError('Split manifest changed')
    records={};words=set();affected={}
    for path in cache_root.glob('*/sample-*.json'):
        record=json.loads(path.read_text());key=record['key']
        if '/val2017/' not in key['image']:continue
        sid='coco2017_'+str(int(Path(key['image']).stem))+'_'+key['target_cefr']
        if sid not in expected_ids:raise DataLeakageError('Foreign COCO checkpoint')
        if sid in records:raise DataLeakageError('Duplicate checkpoint')
        if key['binding_hash']!=binding_hash or record['payload_hash']!=digest(record['matrix']):
            raise DataLeakageError('Checkpoint integrity failed')
        if key['image_sha256']!=references[sid]['image_sha256'] or key['top_k']!=5:
            raise DataLeakageError('Image/K mismatch')
        read_matrix(record['matrix']);records[sid]=record
        candidates=[r['candidate']['word'] for r in record['matrix']['rows']];words.update(candidates)
        if 'sign' in candidates and any(e['source']=='detector' and e['value']=='stop sign' for e in record['matrix']['context_provenance']):
            affected[key['image']]=key['image_sha256']
    if set(records)!=expected_ids:raise DataLeakageError('Missing internal-test checkpoint')
    import yaml
    class_map_path=Path(importlib.util.find_spec('ultralytics').origin).parent/'cfg/datasets/coco.yaml'
    classes=yaml.safe_load(class_map_path.read_text())['names']
    nlp=SpacyEnglish(V2Config(**config['context_parameters']));legacy=EnglishLexicalNormalizer()
    differences=[]
    for word in sorted(words):
        a=legacy.normalize(word);b=nlp.normalize(word)
        for label in classes.values():
            if (len(a)==1 and legacy.normalize(label)==a)!=(len(b)==1 and nlp.normalize(label)==b):
                differences.append((word,label))
    if differences!=[('sign','stop sign')]:raise DataLeakageError('Unexpected normalization differences; stop reconstruction')
    proof={'config_sha256':SHA,'dataset_sha256':file_hash('data/dataset_a.json'),
        'split_sha256':file_hash('data/splits/dataset_a_split.json'),'checkpoint_binding_sha256':binding_hash,
        'script_sha256':file_hash(__file__),'COCO_class_map_sha256':file_hash(class_map_path),
        'normalization_differences':differences,'affected_images':affected,
        'context_score_not_replayed':True,'context_and_educational_weights_exactly_zero':True}
    detection_dir=OUT/'recovered_yolo';missing=[];detections={}
    for image,sha in sorted(affected.items()):
        path=detection_dir/(Path(image).stem+'.json')
        if not path.exists():missing.append(image);continue
        data=json.loads(path.read_text())
        if data['binding']!=proof or data['image']!=image or data['image_sha256']!=sha or data['payload_hash']!=digest(data['objects']):
            raise DataLeakageError('Recovered detection binding differs')
        detections[image]=data['objects']
    print(f'Verified 3000 cached samples / 1000 images. Missing YOLO geometry: {len(missing)} images.')
    if missing and not args.allow_yolo:
        print('No YOLO/BLIP/CLIP inference performed. Exact v2 table blocked; explicit --allow-yolo is required.')
        return
    if missing:
        import torch
        from vocabulary_ranking.datasets.research import ExperimentConfig
        from vocabulary_ranking.vision.detection import YOLOObjectDetector
        from vocabulary_ranking.vision.preprocessing import load_image
        torch.set_num_threads(2);torch.manual_seed(42)
        detector=YOLOObjectDetector(ExperimentConfig.from_dict(config['base']).detector);detector.load()
        if detector._device!='cpu' or detector._model.names!=classes:
            raise DataLeakageError('Recorded CPU/model class identities differ')
        for image in missing:
            if file_hash(image)!=affected[image]:raise DataLeakageError('Image content changed')
            prepared=load_image(image)
            try:objects=[asdict(o) for o in detector.detect(prepared)]
            finally:prepared.rgb.close()
            atomic_json(detection_dir/(Path(image).stem+'.json'),{'binding':proof,'image':image,
                'image_sha256':affected[image],'objects':objects,'payload_hash':digest(objects)})
            detections[image]=objects
    from vocabulary_ranking.criteria.visual import VisualRelevanceScorer
    from vocabulary_ranking.datasets.research import ExperimentConfig
    from vocabulary_ranking.models import DetectedObject,CriterionScores,VocabularyCandidate
    from vocabulary_ranking.ranking.ranker import WeightedSumRanker
    from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
    from vocabulary_ranking.v2.development import write_csv
    base=ExperimentConfig.from_dict(config['base']);scorer=VisualRelevanceScorer(base.visual,normalizer=nlp)
    ranker=WeightedSumRanker(base.weights);per_sample=[]
    for sid,record in sorted(records.items()):
        matrix=read_matrix(record['matrix']);image=record['key']['image'];scores=[];candidate_words=[]
        objects=[DetectedObject(**o) for o in detections[image]] if image in detections else None
        for row in matrix.rows:
            candidate_words.append(row.candidate.word);raw=asdict(row.normalized_scores)
            if objects is not None:raw['visual']=scorer.evaluate(row.candidate,objects).final_score
            # The other visual scores are reusable because every possible COCO
            # object/candidate matching relation was verified identical above.
            scores.append(CriterionScores(**raw))
        ranked=ranker.rank(candidate_words,scores);predicted=[r.word for r in ranked];ref=references[sid]['reference_relevance']
        per_sample.append({'sample_id':sid,'phase':'retrospective_internal_test_fixed_v2_active_scores',
            'precision':precision_at_k(predicted,ref,5),'recall':recall_at_k(predicted,ref,5),
            'f1':f1_at_k(predicted,ref,5),'ndcg':ndcg_at_k(predicted,ref,5),
            'map':average_precision(predicted,ref),'full_ranking':predicted})
    import statistics
    dev=list(csv.DictReader(Path('results/scientific-coco-v2-development/final_freeze/final_development_metrics.csv').open()))
    selected=json.loads(Path('results/scientific-coco-v2-development/final_freeze/fold_selections.json').read_text())
    if any(r['weights']!=config['weights'] for r in selected):raise DataLeakageError('OOF weights are not final weights')
    table=[{'metric':row['metric'],'development':row['mean'],
        'internal_test':statistics.mean(r[row['metric']] for r in per_sample)} for row in dev]
    write_csv(OUT/'table_4_6_v2.csv',table);write_csv(OUT/'v2_internal_per_sample.csv',per_sample)
    atomic_json(OUT/'v2_reconstruction_metadata.json',{**proof,'n_images':1000,'n_samples':3000,
        'new_yolo_images':len(missing),'BLIP_CLIP_inference_calls':0,
        'retrospective_not_new_blind_evaluation':True,'weights_changed_or_tuned':False})
    print('Exact active-weight ranking metrics reconstructed; unused C_ctx was not recomputed. Outputs:',OUT/'table_4_6_v2.csv')


if __name__=='__main__':main()
