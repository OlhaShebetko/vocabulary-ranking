"""Additional frozen-policy evaluation on the PREVIOUSLY SELECTED60 COCO images.

Only CLIP is called for additional candidate embeddings; no YOLO/BLIP inference.
No parameter selection or original artifact writes are possible here.
"""
from pathlib import Path
import sys,json,time,csv,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from run import ROOT,OUT,C,read,write,scores
from generator import select_indices
from vocabulary_ranking.evaluation.checkpoints import file_hash,digest,atomic_json

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--full-holdout',action='store_true');args=parser.parse_args()
 dest=OUT/('control2000' if args.full_holdout else 'control60');dest.mkdir(exist_ok=True)
 frozen_path=OUT/'selected_frozen.json';frozen=json.loads(frozen_path.read_text())
 if file_hash(OUT/'generator.py')!=frozen['code_sha256']:raise ValueError('Selected inference policy changed')
 from vocabulary_ranking.v2.final_evaluation import verify_frozen
 cfg=verify_frozen(ROOT/'configs/experiment.v2.final.json',ROOT/'results/scientific-coco-v2-development/final_freeze/freeze_record.json',frozen['base_config_sha256']).to_dict()
 # Fixed pre-existing scene-diverse selection, not a subset selected by new metrics.
 source_manifest=ROOT/'results/section_4_2_5_human_validation/images.csv'
 if args.full_holdout:
  source_manifest=ROOT/'data/final_holdout_v2/final_holdout.json';payload=json.loads(source_manifest.read_text());bygroup={}
  for r in payload['samples']:bygroup[r['group_id']]={'image_id':r['group_id'],'path':str((source_manifest.parent/r['image']).resolve()),'sha256':r['image_sha256']}
  image_rows=list(bygroup.values())
 else:image_rows=read(source_manifest)
 expected=2000 if args.full_holdout else 60
 selected={r['image_id']:r for r in image_rows};assert len(selected)==expected
 for r in image_rows:
  if not Path(r['path']).is_file() or file_hash(r['path'])!=r['sha256']:raise ValueError('Control original missing/hash mismatch')
 from vocabulary_ranking.datasets.research import ExperimentConfig
 from vocabulary_ranking.v2.method import V2Config,SpacyEnglish,WordNetLexicon,V2CandidateGenerator
 from vocabulary_ranking.cefr.provider import LocalCEFRProvider
 from vocabulary_ranking.lexical.statistics import LocalLexicalStatisticsProvider
 from vocabulary_ranking.models import DetectedObject,SceneContext,ContextEvidence,CEFRLevel
 from vocabulary_ranking.vision.preprocessing import load_image
 import torch
 torch.manual_seed(42);torch.set_num_threads(2)
 base=ExperimentConfig.from_dict(cfg['base']);pipeline=base.build_pipeline()
 method=V2Config(**json.loads((ROOT/'results/scientific-coco-v2-development/tuning/score_cache/binding.json').read_text())['source_method']);nlp=SpacyEnglish(method);wn=WordNetLexicon(method);gen=V2CandidateGenerator(nlp,wn,LocalCEFRProvider(base.cefr_lexicon),LocalLexicalStatisticsProvider(base.lexical_statistics),method)
 pipeline.scorer.visual.normalizer=nlp;pipeline.scorer.contextual.normalizer=nlp
 cefr={r['word'] for r in read(ROOT/'data/cefr.csv')};freq={r['word'] for r in read(ROOT/'data/lexical_statistics.csv')}
 run=ROOT/'results/scientific-coco-v2-final-holdout';binding=json.loads((run/'binding.json').read_text());units={}
 for path in (run/'images').glob('*/complete.json'):
  d=json.loads(path.read_text())
  if d['group_id'] not in selected:continue
  if d['binding_hash']!=digest(binding) or d['payload_hash']!=digest(d['payload']):raise ValueError('Bad source cache')
  units[d['group_id']]=d['payload']
 assert len(units)==expected
 # Source selection is fixed and policy already frozen before any test references.
 refs={r['sample_id']:r for r in json.loads((ROOT/'data/final_holdout_v2/final_holdout.json').read_text())['samples'] if r['group_id'] in selected}
 records=[];new_words=0;clip_images=0;started=time.perf_counter();cache=dest/'checkpoints';cache.mkdir(exist_ok=True)
 control_binding=dict(selected_config_sha256=file_hash(frozen_path),input_manifest_sha256=file_hash(source_manifest),source_binding=digest(binding),images={g:r['sha256'] for g,r in selected.items()})
 if (dest/'binding.json').exists():
  if json.loads((dest/'binding.json').read_text())!=control_binding:raise ValueError('Control checkpoint changed')
 else:atomic_json(dest/'binding.json',control_binding)
 for number,g in enumerate(sorted(units),1):
  u=units[g];path=cache/(g+'.json')
  if path.exists():
   d=json.loads(path.read_text());assert d['binding']==digest(control_binding) and d['payload_hash']==digest(d['payload']);payload=d['payload']
  else:
   start=time.perf_counter();objects=[DetectedObject(**{**o,'bbox':tuple(o['bbox'])}) for o in u['objects']];context=SceneContext(**{**u['context'],'provenance':tuple(ContextEvidence(**v) for v in u['context']['provenance'])});pool=gen.generate(objects,context);candidates={x.word:x for x in pool};baseline=u['matrices']['A2']['rows'];basewords=[r['candidate']['word'] for r in baseline]
   if not set(basewords)<=set(candidates):raise ValueError('Pool lost base candidate')
   # Scores for all image-grounded hypotheses; no dictionary-wide CLIP scan.
   image=load_image(selected[g]['path']);matrices={}
   try:
    for level in ['A2','B1','B2']:
     matrix=pipeline.scorer.evaluate(image,objects,context,pool,CEFRLevel(level));new={r.candidate.word:list(r.raw_scores.as_dict()[c] for c in C) for r in matrix.rows}
     old={r['candidate']['word']:[r['normalized_scores'][c] for c in C] for r in u['matrices'][level]['rows']}
     for w in basewords:
      if abs(new[w][1]-old[w][1])>1e-6:raise ValueError('CLIP common-word compatibility failure')
      new[w]=old[w] # baseline remains exactly original cached criteria.
     matrices[level]={'words':[r.word for r in pool],'scores':[new[r.word] for r in pool],'sources':[list(r.sources) for r in pool]}
   finally:image.rgb.close()
   payload=dict(basewords=basewords,matrices=matrices,additional_hypotheses=len(pool)-len(basewords),seconds=time.perf_counter()-start);atomic_json(path,dict(binding=digest(control_binding),payload=payload,payload_hash=digest(payload)));clip_images+=1
  p=payload['matrices']['A2'];v=frozen['selected'];ii=select_indices(payload['basewords'],p['words'],p['scores'],p['sources'],cefr,freq,v['budget'],v['margin']);new_words+=len(ii)-len(payload['basewords'])
  for level in ['A2','B1','B2']:
   p=payload['matrices'][level];index={w:i for i,w in enumerate(p['words'])};gold=refs[g+'_'+level]['reference_relevance']
   for name,indices in [('proposed_v2',[index[w] for w in payload['basewords']]),(v['name'],ii)]:records.append(dict(image_id=g,target_level=level,configuration=name,**scores([p['words'][i] for i in indices],[p['scores'][i] for i in indices],gold,cfg['weights'])))
  print(number,'/',expected,'complete',flush=True)
 import statistics
 summary=[]
 for name in ['proposed_v2',frozen['selected']['name']]:
  sub=[r for r in records if r['configuration']==name];summary.append(dict(configuration=name,n_images=expected,n_records=3*expected,**{k:statistics.mean(r[k] for r in sub) for k in ['n_candidates','gold_coverage','precision','recall','ndcg','map','empty_top5_record']},missing_slot_fraction=sum(r['missing_slots'] for r in sub)/(5*len(sub))))
 write(dest/'per_record.csv',records);write(dest/'summary.csv',summary);atomic_json(dest/('replay_last.json' if (dest/'metadata.json').exists() else 'metadata.json'),dict(selected_config_sha256=file_hash(frozen_path),n_images=expected,n_records=3*expected,extra_admitted_image_words=new_words,new_clip_image_calls_this_run=clip_images,yolo_calls=0,blip_calls=0,elapsed_seconds=time.perf_counter()-started,total_saved_pool_scoring_seconds=sum(json.loads(p.read_text())['payload']['seconds'] for p in cache.glob('*.json')),control_status='additional post-hoc reuse of previously evaluated fixed image set; NOT untouched test',original_weights_unchanged=True))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
