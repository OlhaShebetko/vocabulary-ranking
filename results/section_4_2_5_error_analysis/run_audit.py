"""Read-only final holdout error accounting; no model inference or tuning."""
import csv,json,math,statistics,sys,os
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.evaluation.checkpoints import file_hash,digest
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
from vocabulary_ranking.vocabulary.normalization import EnglishLexicalNormalizer
OUT=Path(__file__).parent;RUN=ROOT/'results/scientific-coco-v2-final-holdout'
def write(name,rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
def main():
 if (OUT/'ERROR_ANALYSIS_REPORT.md').exists():raise FileExistsError('Audit completed')
 cfgp=ROOT/'configs/experiment.v2.final.json';sha=file_hash(cfgp);assert sha=='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041';cfg=json.loads(cfgp.read_text())
 complete=json.loads((RUN/'COMPLETE.json').read_text());protected=json.loads((RUN/'protected_inventory.json').read_text())
 for p,h in complete['artifacts'].items():assert file_hash(RUN/p)==h
 for p,h in protected.items():assert file_hash(p)==h
 manifestp=ROOT/'data/final_holdout_v2/manifest.json';assert file_hash(manifestp)=='e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115'
 manifest=json.loads(manifestp.read_text())
 for p,h in manifest['artifact_sha256'].items():assert file_hash(manifestp.parent/p)==h
 refs=json.loads((manifestp.parent/'final_holdout.json').read_text())['samples'];refs={r['sample_id']:r for r in refs};assert len(refs)==6000
 binding=json.loads((RUN/'binding.json').read_text());pred={r['sample_id']:r for r in csv.DictReader((RUN/'per_sample_results.csv').open()) if r['ranking_method']=='proposed'};assert set(pred)==set(refs)
 resources={}
 for name,key in [('cefr','cefr_lexicon'),('frequency','lexical_statistics')]:
  p=Path(cfg['base'][key]);resources[name]={r['word'] for r in csv.DictReader(p.open())}
  assert all(r['ground_truth']['resources_sha256'][str(p)]==file_hash(p) for r in list(refs.values())[:1])
 compatible=resources['cefr']&resources['frequency'];normalizer=EnglishLexicalNormalizer();allrows=[];missing=[];examples=[];hashes={};seen=set();global_candidates=set()
 for path in sorted((RUN/'images').glob('*/complete.json')):
  d=json.loads(path.read_text());u=d['payload'];g=d['group_id'];assert d['binding_hash']==digest(binding) and d['payload_hash']==digest(u) and d['stage']=='complete' and g not in seen;seen.add(g);hashes[str(path)]=file_hash(path)
  objects=set(w for o in u['objects'] for w in normalizer.normalize(o['label']));caption=set(normalizer.normalize(u['caption']['text'] if isinstance(u['caption'],dict) else u['caption']))
  context=u['candidate_context'];structured=set(w for k in ['scene_labels','actions','roles','attributes','related_concepts'] for v in context.get(k,[]) for w in normalizer.normalize(v))
  for level in ['A2','B1','B2']:
   sid=g+'_'+level;r=refs[sid];assert r['image_sha256']==u['image_sha256'];gold={w for w,v in r['reference_relevance'].items() if v>0};matrix=u['matrices'][level];rows=matrix['rows'];candidates={x['candidate']['word'] for x in rows};global_candidates|=candidates
   assert matrix['normalization_parameters']['strategy']=='identity' and all(x['raw_scores']==x['normalized_scores'] for x in rows)
   totals={x['candidate']['word']:sum(x['normalized_scores'][c]*cfg['weights'][c] for c in ['visual','semantic','cefr','educational','context']) for x in rows};sem={x['candidate']['word']:x['normalized_scores']['semantic'] for x in rows}
   order=sorted(candidates,key=lambda w:(-totals[w],-sem[w],w));assert order==json.loads(pred[sid]['full_ranking']);top=set(order[:5]);tp=top&gold;fp=top-gold;fn=gold-top;tn=(candidates|gold)-gold-top
   metrics=dict(zip(['precision','recall','f1','ndcg','map'],[precision_at_k(order,r['reference_relevance'],5),recall_at_k(order,r['reference_relevance'],5),f1_at_k(order,r['reference_relevance'],5),ndcg_at_k(order,r['reference_relevance'],5),average_precision(order,r['reference_relevance'])]))
   assert all(abs(metrics[k]-float(pred[sid][k]))<1e-12 for k in metrics)
   n=len(gold);gen=gold&candidates;comp=gold&compatible
   row=dict(sample_id=sid,image_id=g,image_path=str((manifestp.parent/r['image']).resolve()),target_level=level,tp=len(tp),fp=len(fp),fn=len(fn),tn_conditional=len(tn),missing_top5_slots=5-len(top),n_reference=n,n_candidates=len(candidates),n_reference_generated=len(gen),n_reference_missing=len(gold-candidates),n_resource_compatible=len(comp),n_outside_resources=len(gold-compatible),n_resource_present_not_generated=len(comp-candidates),reference_size_upper_bound=min(5,n)/n if n else 0,resource_upper_bound=min(5,len(comp))/n if n else 0,candidate_upper_bound=min(5,len(gen))/n if n else 0,generated_reference_coverage=len(gen)/n if n else 0,resource_reference_coverage=len(comp)/n if n else 0,**metrics)
   allrows.append(row)
   for w in sorted(gold-candidates):missing.append(dict(sample_id=sid,image_id=g,target_level=level,word=w,reference_grade=r['reference_relevance'][w],in_cefr=w in resources['cefr'],in_frequency=w in resources['frequency'],in_normalized_detector_labels=w in objects,in_normalized_caption=w in caption,in_normalized_structured_context=w in structured,cause='not_generated; detector/caption error causality not established'))
   if (fp or fn):examples.append(dict(**{k:row[k] for k in ['sample_id','image_id','image_path','target_level']},top5=order[:5],positive_reference=sorted(gold),fp=sorted(fp),fn=sorted(fn),reference_relevance=r['reference_relevance'],fn_in_candidates={w:w in candidates for w in sorted(fn)},candidate_scores={x['candidate']['word']:dict(criteria=x['normalized_scores'],final_score=totals[x['candidate']['word']]) for x in rows},cause='annotation-relative error; semantic cause unverified'))
 assert len(seen)==2000 and len(allrows)==6000 and len({r['image_sha256'] for r in refs.values()})==2000
 for row in allrows:
  gold={w for w,v in refs[row['sample_id']]['reference_relevance'].items() if v>0};row['n_gold_in_empirical_global_candidate_union']=len(gold&global_candidates)
 confusion=[];coverage=[];upper=[]
 for level in ['all','A2','B1','B2']:
  sub=[r for r in allrows if level=='all' or r['target_level']==level];total=lambda k:sum(r[k] for r in sub);avg=lambda k:statistics.mean(r[k] for r in sub)
  confusion.append(dict(target_level=level,n_images=len({r['image_id'] for r in sub}),n_records=len(sub),tp=total('tp'),fp=total('fp'),fn=total('fn'),tn_conditional=total('tn_conditional'),missing_slots=total('missing_top5_slots'),macro_precision=avg('precision'),macro_recall=avg('recall'),micro_recall=total('tp')/total('n_reference'),universe='candidate union positive reference; unjudged treated nonpositive operationally'))
  coverage.append(dict(target_level=level,n_records=len(sub),n_positive_occurrences=total('n_reference'),n_resource_compatible=total('n_resource_compatible'),n_outside_resources=total('n_outside_resources'),n_generated=total('n_reference_generated'),n_not_generated=total('n_reference_missing'),n_resource_present_not_generated=total('n_resource_present_not_generated'),resource_coverage_micro=total('n_resource_compatible')/total('n_reference'),generated_coverage_micro=total('n_reference_generated')/total('n_reference'),resource_coverage_macro=avg('resource_reference_coverage'),generated_coverage_macro=avg('generated_reference_coverage'),n_gold_in_empirical_global_candidate_union=total('n_gold_in_empirical_global_candidate_union')))
  upper.append(dict(target_level=level,n_records=len(sub),reference_only_recall_upper_bound=avg('reference_size_upper_bound'),resource_recall_upper_bound=avg('resource_upper_bound'),candidate_recall_upper_bound=avg('candidate_upper_bound'),actual_recall=avg('recall'),loss_resource=avg('reference_size_upper_bound')-avg('resource_upper_bound'),loss_generation=avg('resource_upper_bound')-avg('candidate_upper_bound'),gap_ranking=avg('candidate_upper_bound')-avg('recall')))
 original=list(csv.DictReader((RUN/'tp_fp_fn.csv').open()))
 for row,old in zip(confusion,original):
  assert all(row[k]==int(old[k]) for k in ['tp','fp','fn','tn_conditional'])
 assert abs(confusion[0]['macro_precision']-.28873333333333334)<1e-12 and abs(confusion[0]['macro_recall']-.19184137080752436)<1e-12
 write('confusion_matrix.csv',confusion);write('per_image_error_analysis.csv',allrows);write('candidate_generation_errors.csv',missing);write('candidate_coverage.csv',coverage);write('recall_upper_bound.csv',upper)
 # Deterministic diverse examples: two per level and short/empty/nonempty categories.
 chosen=[];used=set()
 for level in ['A2','B1','B2']:
  for field in ['fp','fn']:
   options=[r for r in examples if r['target_level']==level and r[field] and r['image_id'] not in used]
   for r in sorted(options,key=lambda r:r['sample_id'])[:2]:chosen.append(r);used.add(r['image_id'])
 write('fp_fn_examples.csv',chosen)
 os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.mplcache'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 c=confusion[0];fig,ax=plt.subplots(figsize=(7,5));data=[[c['tp'],c['fn']],[c['fp'],c['tn_conditional']]];ax.imshow(data,cmap='Blues')
 for i in range(2):
  for j in range(2):ax.text(j,i,f'{[ ["TP","FN"],["FP*","TN*"] ][i][j]}\n{data[i][j]:,}',ha='center',va='center',fontsize=15,color='white' if data[i][j]>20000 else 'black')
 ax.set_xticks([0,1],['У TOP-5','Поза TOP-5']);ax.set_yticks([0,1],['Позитивний еталон','Не позитивний еталон*']);ax.set_title('Proposed v2: умовна матриця відповідності еталону');fig.text(.5,.02,'* Локальна множина: кандидати ∪ позитивні еталони; не повна семантична розмітка.',ha='center',fontsize=8);fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(OUT/'confusion_matrix.png',dpi=300);plt.close(fig)
 for p,h in hashes.items():assert file_hash(p)==h
 for p,h in protected.items():assert file_hash(p)==h
 assert file_hash(cfgp)==sha
 metadata=dict(config_sha256=sha,checkpoint_sha256=hashes,n_images=2000,n_records=6000,empirical_global_candidate_union_size=len(global_candidates),all_metrics_reproduced=True,all_original_counts_reproduced=True,inference_calls=0)
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2));(OUT/'summary.json').write_text(json.dumps(dict(confusion=confusion,coverage=coverage,upper=upper,examples=len(chosen)),indent=2))
 print(json.dumps(dict(confusion=confusion,coverage=coverage,upper=upper),indent=2))
if __name__=='__main__':main()
