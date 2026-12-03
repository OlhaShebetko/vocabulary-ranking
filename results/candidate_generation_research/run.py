"""Development-only exact cached candidate-admission experiment + old count figures."""
from pathlib import Path
import sys,json,csv,random,time,statistics,math,os
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'));OUT=Path(__file__).parent
from generator import select_indices
from vocabulary_ranking.v2.development import load_development
from vocabulary_ranking.datasets.schema import require_development
from vocabulary_ranking.evaluation.checkpoints import file_hash,digest
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,ndcg_at_k,average_precision
C=('visual','semantic','cefr','educational','context')
def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def scores(words,values,gold,weights):
 totals={w:sum(x*weights[c] for c,x in zip(C,s)) for w,s in zip(words,values)};sem={w:s[1] for w,s in zip(words,values)};order=sorted(words,key=lambda w:(-totals[w],-sem[w],w));G={w for w,x in gold.items() if x>0};a=len(G&set(words))
 return dict(n_candidates=len(words),gold_coverage=a/len(G) if G else 0.,precision=precision_at_k(order,gold,5),recall=recall_at_k(order,gold,5),ndcg=ndcg_at_k(order,gold,5),map=average_precision(order,gold),missing_slots=5-min(5,len(order)),empty_top5_record=float(len(order)<5))
def main():
 if (OUT/'selected_frozen.json').exists():raise FileExistsError('Already frozen; do not retune')
 research=json.loads((OUT/'research_config.json').read_text());cfgp=ROOT/research['base_config'];cfg=json.loads(cfgp.read_text());assert file_hash(cfgp)=='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
 dataset=ROOT/'data/dataset_a.json';split=ROOT/'data/splits/dataset_a_split.json';prior=ROOT/'results/scientific-coco-v2-development/tuning';manifest=json.loads((prior/'fold_manifest.json').read_text());binding=json.loads((prior/'score_cache/binding.json').read_text());assert file_hash(dataset)==manifest['dataset_sha256'] and file_hash(split)==manifest['original_split_sha256']
 part=load_development(dataset,split);require_development(part);samples={s.sample_id:s for s in part.samples};groups=sorted({s.group_id for s in part.samples});assert len(groups)==4000 and len(samples)==12000
 shuffled=list(groups);random.Random(42).shuffle(shuffled);fit=set(shuffled[:3200]);validation=set(shuffled[3200:]);assert not fit&validation and fit|validation==set(groups)
 (OUT/'development_partition.json').write_text(json.dumps(dict(seed=42,fit_groups=sorted(fit),validation_groups=sorted(validation),dataset_sha256=file_hash(dataset),split_sha256=file_hash(split)),indent=2))
 cefr={r['word'] for r in read(ROOT/'data/cefr.csv')};freq={r['word'] for r in read(ROOT/'data/lexical_statistics.csv')}
 variants=[dict(name='proposed_v2',budget=0,margin=0),*research['variants']];metrics=[];hashes={};timings={v['name']:0. for v in variants};seen=set()
 for path in sorted((prior/'score_cache').glob('*.json')):
  if path.name=='binding.json':continue
  d=json.loads(path.read_text());u=d['payload'];g=u['group_id'];assert g in groups and g not in seen and d['binding']==digest(binding) and d['payload_hash']==digest(u);seen.add(g);hashes[str(path)]=file_hash(path)
  base=u['variants']['v1_candidates|A2'];pool=u['variants']['P3_original_v2|A2'];base_index={w:i for i,w in enumerate(base['words'])};pi={w:i for i,w in enumerate(pool['words'])}
  for w,i in base_index.items():assert pool['scores'][pi[w]]==base['scores'][i]
  for v in variants:
   start=time.perf_counter();indices=select_indices(base['words'],pool['words'],pool['scores'],pool['sources'],cefr,freq,v['budget'],v['margin']);words=[pool['words'][i] for i in indices];timings[v['name']]+=time.perf_counter()-start
   for level in ['A2','B1','B2']:
    sid=g+'_'+level;s=samples[sid];p=u['variants']['P3_original_v2|'+level];assert p['words']==pool['words']
    start=time.perf_counter();m=scores(words,[p['scores'][i] for i in indices],s.reference_relevance,cfg['weights']);timings[v['name']]+=time.perf_counter()-start
    metrics.append(dict(sample_id=sid,image_id=g,target_level=level,partition='fit' if g in fit else 'validation',configuration=v['name'],**m))
 assert seen==set(groups)
 fields=['n_candidates','gold_coverage','precision','recall','ndcg','map','empty_top5_record'];summaries=[]
 for phase in ['fit','validation','all_development']:
  for v in variants:
   sub=[r for r in metrics if r['configuration']==v['name'] and (phase=='all_development' or r['partition']==phase)]
   summaries.append(dict(partition=phase,configuration=v['name'],n_images=len({r['image_id'] for r in sub}),n_records=len(sub),**{k:statistics.mean(r[k] for r in sub) for k in fields},missing_slot_fraction=sum(r['missing_slots'] for r in sub)/(5*len(sub)),cached_select_rank_metrics_seconds_all4000=timings[v['name']]))
 fitrows=[r for r in summaries if r['partition']=='fit' and r['configuration']!='proposed_v2'];winner=sorted(fitrows,key=lambda r:(-r['ndcg'],r['configuration']))[0];selected=next(v for v in research['variants'] if v['name']==winner['configuration'])
 # Freeze before inspecting ANY test artifact; no validation metric enters choice.
 (OUT/'selected_frozen.json').write_text(json.dumps(dict(selected=selected,weights=cfg['weights'],base_config_sha256=file_hash(cfgp),selection_partition='original Dataset A development / fit3200',selection_metric='NDCG@5',selection_score=winner['ndcg'],code_sha256=file_hash(OUT/'generator.py'),config_sha256=file_hash(OUT/'research_config.json'),test_results_used_for_selection=False,caveat='post-hoc exploratory after previous test audits; no untouched generalization claim'),indent=2))
 write(OUT/'development_comparison.csv',summaries);write(OUT/'development_per_record.csv',metrics)
 (OUT/'replay_verification.json').write_text(json.dumps(dict(n_groups=4000,n_samples=12000,cache_hashes=hashes,shared_base_scores_equal=True,neural_inference_calls=0,cost_scope='cached policy selection+weighted ranking+metrics only; excludes original inference and NLP/pool generation'),indent=2))
 matrices()
 for p,h in hashes.items():assert file_hash(p)==h
 print(json.dumps(dict(selected=selected,summaries=summaries),indent=2))
def matrices(*, clean_all=False):
 # Original Proposed v2 counts are diagnostics only, after experimental policy freeze.
 source=ROOT/'results/section_4_2_5_recall_methodology_audit/per_record_verified.csv';rows=read(source);assert len(rows)==6000;counts=[]
 for level in ['all','A2','B1','B2']:
  sub=[r for r in rows if level=='all' or r['target_level']==level];counts.append(dict(level=level,n_records=len(sub),tp=sum(int(r['tp']) for r in sub),fp=sum(int(r['fp']) for r in sub),fn=sum(int(r['fn']) for r in sub),tn_conditional=sum(int(r['tn_conditional']) for r in sub)))
 assert [counts[0][k] for k in ['tp','fp','fn','tn_conditional']]==[8662,18002,35030,5634]
 for k in ['tp','fp','fn','tn_conditional']:assert counts[0][k]==sum(r[k] for r in counts[1:])
 if not clean_all:write(OUT/'original_v2_confusion_counts.csv',counts)
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for r in counts:
  if clean_all and r['level']!='all':continue
  fig,ax=plt.subplots(figsize=(10,6));a=[[r['tp'],r['fn']],[r['fp'],r['tn_conditional']]];ax.pcolormesh([-.5,.5,1.5],[-.5,.5,1.5],a,cmap='Blues',shading='flat');ax.set_xlim(-.5,1.5);ax.set_ylim(1.5,-.5);ax.set_aspect('equal')
  for i in range(2):
   for j in range(2):ax.text(j,i,([["TP","FN"],["FP","TN"]] if clean_all else [["TP","FN"],["FP*","TN* (умовне)"]])[i][j]+'\n'+(format(a[i][j],',').replace(',',' ') if clean_all else format(a[i][j],',')),ha='center',va='center',fontsize=15,color='white' if a[i][j]>max(map(max,a))*.65 else 'black')
  ax.set_xticks([0,1],['У TOP-5','Поза TOP-5']);ax.set_yticks([0,1],['Позитивне в еталоні','Не позитивне в еталоні' if clean_all else 'Не позитивне в еталоні*']);ax.set_xlabel('Результат ранжування');ax.set_ylabel('Статус за автоматичним еталоном')
  if not clean_all:
   suffix='' if r['level']=='all' else '\nРівень '+r['level'];fig.suptitle('Матриця відповідності результатів ранжування TOP-5\nавтоматично сформованому еталону на незалежній вибірці MS COCO train2017'+suffix,fontsize=11)
   fig.text(.5,.025,'* FP/TN умовні: локальна множина Cᵢ ∪ Gᵢ; відсутність у позитивному еталоні\nне доводить семантичної нерелевантності. Accuracy/Specificity не використовуються.',ha='center',fontsize=9)
  fig.tight_layout(rect=[0,.09,1,.88])
  for ext in ['png','svg']:fig.savefig(OUT/f'confusion_{r["level"]}{"_clean" if clean_all else ""}.{ext}',dpi=300,**({'bbox_inches':'tight','pad_inches':.05} if clean_all else {}))
  plt.close(fig)
if __name__=='__main__':main()
