"""Independent set/Fraction accounting; never imports a model or changes inputs."""
from pathlib import Path
import csv,json,hashlib,statistics
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def canonical_digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def components(g,a,tp):
 if not 0<=tp<=min(5,a)<=min(5,g) or a>g:raise ValueError('Count invariant')
 if not g:return dict(actual=F(0),all_gold_oracle=F(0),candidate_oracle=F(0),empty_loss=F(1),slots_loss=F(0),generation_loss=F(0),ranking_loss=F(0))
 return dict(actual=F(tp,g),all_gold_oracle=F(min(5,g),g),candidate_oracle=F(min(5,a),g),empty_loss=F(0),slots_loss=F(g-min(5,g),g),generation_loss=F(min(5,g)-min(5,a),g),ranking_loss=F(min(5,a)-tp,g))
def write(p,rows):
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
 if (OUT/'REPORT_UK.md').exists():raise FileExistsError('Completed audit cannot be overwritten')
 run=ROOT/'results/scientific-coco-v2-final-holdout';old=ROOT/'results/section_4_2_5_error_analysis';refdir=ROOT/'data/final_holdout_v2';cfg=ROOT/'configs/experiment.v2.final.json'
 inputs=[cfg,refdir/'manifest.json',refdir/'final_holdout.json',run/'per_sample_results.csv',old/'per_image_error_analysis.csv',old/'recall_upper_bound.csv',run/'tp_fp_fn.csv',ROOT/'data/cefr.csv',ROOT/'data/lexical_statistics.csv',ROOT/'src/vocabulary_ranking/datasets/ground_truth.py',ROOT/'src/vocabulary_ranking/evaluation/diagnostics.py']
 hashes={str(p):sha(p) for p in inputs};assert sha(cfg)=='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041';assert sha(refdir/'manifest.json')=='e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115'
 manifest=json.loads((refdir/'manifest.json').read_text())
 for p,h in manifest['artifact_sha256'].items():assert sha(refdir/p)==h
 complete=json.loads((run/'COMPLETE.json').read_text())
 for p,h in complete['artifacts'].items():assert sha(run/p)==h
 samples=json.loads((refdir/'final_holdout.json').read_text())['samples'];refs={r['sample_id']:r for r in samples};pred={r['sample_id']:r for r in read(run/'per_sample_results.csv') if r['ranking_method']=='proposed'};saved={r['sample_id']:r for r in read(old/'per_image_error_analysis.csv')}
 cefr={r['word'] for r in read(ROOT/'data/cefr.csv')};freq={r['word'] for r in read(ROOT/'data/lexical_statistics.csv')}
 rows=[];group_ids=set();checkpoints={}
 # Stored wrapper payload digest uses the repository's canonical JSON; no scoring imports.
 import sys;sys.path.insert(0,str(ROOT/'src'))
 from vocabulary_ranking.evaluation.checkpoints import digest
 binding=json.loads((run/'binding.json').read_text())
 for p in sorted((run/'images').glob('*/complete.json')):
  d=json.loads(p.read_text());u=d['payload'];group=d['group_id'];assert d['stage']=='complete' and d['binding_hash']==digest(binding) and d['payload_hash']==digest(u) and group not in group_ids;group_ids.add(group);checkpoints[str(p)]=sha(p)
  for level in ['A2','B1','B2']:
   sid=group+'_'+level;ref=refs[sid];G={w for w,v in ref['reference_relevance'].items() if v>0};C={r['candidate']['word'] for r in u['matrices'][level]['rows']};rank=json.loads(pred[sid]['full_ranking']);assert set(rank)==C and len(rank)==len(C);S=set(rank[:5]);assert json.loads(pred[sid]['top5'])==rank[:5]
   assert ref['group_id']==group and ref['image_sha256']==u['image_sha256'];assert G<=cefr and G<=freq
   for pth,h in ref['ground_truth']['resources_sha256'].items():assert hashes[pth]==h
   tp=len(G&S);fp=len(S-G);fn=len(G-S);tn=len(C-(G|S));g=len(G);a=len(G&C);v=components(g,a,tp)
   assert tp+fp+5-len(S)==5 and tp+fn==g and tp+fp+fn+tn==len(C|G)
   assert len(C)==tp+fp+tn+(a-tp)
   assert fn==(g-a)+max(a-5,0)+(min(5,a)-tp)
   assert fn==(g-min(5,g))+(min(5,g)-min(5,a))+(min(5,a)-tp)
   assert sum(v[k] for k in ['empty_loss','slots_loss','generation_loss','ranking_loss'])+v['actual']==1
   assert abs(float(v['actual'])-float(pred[sid]['recall']))<1e-12 and abs(tp/5-float(pred[sid]['precision']))<1e-12
   for k,value in [('tp',tp),('fp',fp),('fn',fn),('tn_conditional',tn),('n_reference',g),('n_reference_generated',a)]:assert int(saved[sid][k])==value
   assert abs(float(v['candidate_oracle'])-float(saved[sid]['candidate_upper_bound']))<1e-12
   rows.append(dict(sample_id=sid,image_id=group,target_level=level,g=g,a=a,tp=tp,fp=fp,fn=fn,tn_conditional=tn,n_candidates=len(C),missing_slots=5-len(S),not_generated=g-a,unavoidable_slots_available=max(a-5,0),avoidable_retrieval_misses=min(5,a)-tp,**v))
 assert len(rows)==6000 and len(group_ids)==2000 and set(pred)==set(refs)==set(saved)
 summary=[]
 for label in ['all','A2','B1','B2']:
  r=[x for x in rows if label=='all' or x['target_level']==label];n=len(r);sumkey=lambda k:sum(x[k] for x in r);means={k:float(sumkey(k)/n) for k in ['actual','all_gold_oracle','candidate_oracle','empty_loss','slots_loss','generation_loss','ranking_loss']};tp=sumkey('tp');fp=sumkey('fp');g=sumkey('g')
  summary.append(dict(target_level=label,n_records=n,n_images=len({x['image_id'] for x in r}),n_empty=sum(x['g']==0 for x in r),tp=tp,fp=fp,fn=sumkey('fn'),tn_conditional=sumkey('tn_conditional'),positive_reference_occurrences=g,actual_predictions=tp+fp,missing_slots=sumkey('missing_slots'),fixed_slots=5*n,precision_at5=tp/(5*n),retrieved_micro_precision=tp/(tp+fp),micro_recall=tp/g,not_generated=sumkey('not_generated'),unavoidable_slots_available=sumkey('unavoidable_slots_available'),avoidable_retrieval_misses=sumkey('avoidable_retrieval_misses'),**means))
 allrow=summary[0];assert abs(allrow['candidate_oracle']-.1978391442303928)<1e-15;assert abs(allrow['all_gold_oracle']-.7046263211778353)<1e-15
 csvrows=[{k:float(v) if isinstance(v,F) else v for k,v in x.items()} for x in rows];write(OUT/'per_record_verified.csv',csvrows);write(OUT/'summary.csv',summary)
 report(summary)
 for p,h in hashes.items():assert sha(p)==h
 for p,h in checkpoints.items():assert sha(p)==h
 (OUT/'verification.json').write_text(json.dumps(dict(n_records=6000,n_images=2000,all_set_invariants_passed=True,all_saved_recalls_reproduced=True,resource_positive_coverage=1.,n_positive_not_in_cefr=0,n_positive_not_in_frequency=0,neural_inference_calls=0,inputs_sha256=hashes,checkpoints_sha256=checkpoints),indent=2))
 print(json.dumps(summary,indent=2))

def report(summary):
 a=summary[0]
 s=r'''# Додатковий методологічний аудит Recall@5 та аналізу помилок

## Джерела й незалежне відтворення

COCO train2017 final blind holdout:2000 фізичних зображень,6000 записів A2/B1/B2. Перевірено sealed manifest, reference derivatives, completed checkpoint payload/binding hashes, image identities і початкові result seals. Перерахунок використовує sets зі збережених candidate matrices, full rankings та reference_relevance; **жодного inference, tuning, редагування ваг/еталонів/старих results**. Арифметика oracle і decomposition обчислена незалежно через Python Fraction, потім перетворена у float для CSV. Нові outputs — лише в цьому каталозі.

Джерела: `results/scientific-coco-v2-final-holdout/images/*/complete.json` → payload.matrices[level].rows.candidate.word; `per_sample_results.csv` → proposed full_ranking/top5/precision/recall; `data/final_holdout_v2/final_holdout.json` → reference_relevance. Звірено з `results/section_4_2_5_error_analysis/per_image_error_analysis.csv` і `recall_upper_bound.csv`. Source hashes: verification.json.

## 1. Точна формула кандидатного максимуму

Для запису i: G_i={w:g_i(w)>0}, C_i — кандидати, S_i — збережений TOP-5, S_i⊆C_i. Позначимо g_i=|G_i|, a_i=|G_i∩C_i|, t_i=|G_i∩S_i|, K=5, N=6000.

R_i = t_i/g_i при g_i>0, і 0 при g_i=0.

**Кандидатний oracle:** Q_i=min(5,a_i)/g_i при g_i>0, і 0 при g_i=0.

**Macro Q=(1/N)ΣQ_i=0.1978391442303928. Значення підтверджено.** min(5,a_i) явно обмежує число retrieved positives п’ятьма. Формула a_i/g_i — інша величина: coverage без обмеження K; її не можна називати максимальним Recall@5.

Oracle допускає знання G лише для діагностичної верхньої межі; це не новий реалізований ranker і не підтверджений результат навчання. Для binary Recall цієї межі можна досягти розміщенням до5 наявних positives першими, без зміни C. Це не одночасний optimum graded NDCG чи семантики.

## 2. Порожні еталони та повний доступ до еталонних слів

За поточним metric convention порожній позитивний G має R_i=Q_i=0. Records не відкидаються і залишаються у N. Порожній еталон не означає, що фото не містить корисних слів.

При всіх G серед кандидатів верхня межа B_i=min(5,g_i)/g_i (g_i>0), і 0 інакше. **Macro B=0.7046263211778353**, а не1. Значення обмежують довгі G та zero-reference convention. Без TOP5-ліміту за всіх G серед C macro ceiling дорівнював би частці непорожніх G, а не1.

## 3. Втрати без подвійного підрахунку

Визначимо H_i=1[g_i>0]. Для кожного запису:

- E_i=1−H_i: вплив empty-reference convention.
- L_slot,i=H_i−B_i: обмеження TOP5 за ідеально повного покриття еталона.
- L_gen,i=B_i−Q_i: додатковий розрив через наявну множину кандидатів після врахування ліміту5.
- L_rank,i=Q_i−R_i: розрив між candidate-conditioned oracle і фактичним TOP5.

**1−R_i=E_i+L_slot,i+L_gen,i+L_rank,i.** Кожен компонент невід’ємний; рівність перевірена для всіх6000 records у точній раціональній арифметиці. Усереднення зберігає рівність. Не слід додавати (g_i−a_i)/g_i до L_slot,i і L_rank,i: така інша coverage-втрата може врахувати ті самі недоступні позиції двічі.

Це послідовна математична decomposition (спочатку K, потім C, потім retrieval), а не унікальна причинна атрибуція. За іншого порядку контрфактичних обмежень компоненти зміняться. Для порожніх G не можна приписати 1−0 лімітуTOP5: там немає позитивних одиниць, які можна retrieve.

'''
 s+='| Компонент | Macro значення |\n|---|---:|\n'
 for name,k in [('Empty-reference convention','empty_loss'),('TOP5-limit при повному еталонному покритті','slots_loss'),('Додаткове обмеження кандидатної множини','generation_loss'),('Розрив ранжування/відбору','ranking_loss'),('Фактичний Recall@5','actual')]:s+=f'| {name} | {a[k]} |\n'
 s+=f"\nСума чотирьох втрат: {1-a['actual']}. Без empty-reference convention три retrieval-компоненти пояснюють H−R; на непорожній підмножині можна нормувати всі три на кількість непорожніх records. Це інша умовна оцінка, не заміна початкового macro.\n\n"
 s+='| CEFR | Records | Empty G | B: всі G доступні | Q: наявні кандидати | R: фактично |\n|---|---:|---:|---:|---:|---:|\n'
 for r in summary:s+=f"| {r['target_level']} | {r['n_records']} | {r['n_empty']} | {r['all_gold_oracle']} | {r['candidate_oracle']} | {r['actual']} |\n"
 s+='\n## 4. Абсолютні counts та інваріанти\n\n| CEFR | TP | FP* | FN | TN* | Missing slots |\n|---|---:|---:|---:|---:|---:|\n'
 for r in summary:s+=f"| {r['target_level']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn_conditional']} | {r['missing_slots']} |\n"
 s+=f'''
Для кожного record перевірено TP+FN=g; TP+FP=|S|; TP+FP+missing_slots=5; TP+FP+FN+TN=|C∪G|. Прогнози не містять дублікатів і належать C.

Сумарно TP={a['tp']}, FP={a['fp']}, FN={a['fn']}, conditional TN={a['tn_conditional']}, positives={a['positive_reference_occurrences']}. Actual retrieved words={a['actual_predictions']}, missing_slots={a['missing_slots']}; разом30000slots.

- P@5=ΣTP/(5N)={a['precision_at5']}; для однаковогоK це збігається ізmacro P@5.
- Retrieved micro precision=ΣTP/(ΣTP+ΣFP)={a['retrieved_micro_precision']}; інший знаменник.
- Macro Recall@5=mean(t_i/g_i зempty→0)={a['actual']}.
- Micro Recall=ΣTP/Σg={a['micro_recall']}; не повинен дорівнюватиmacro через різні ваги reference sizes іemptyrecords.

FN={a['not_generated']} непокритих candidate set одиниць + {a['unavoidable_slots_available']} positives понадK серед доступних + {a['avoidable_retrieval_misses']} positives, які ще можна було retrieve за цієїC. Це окрема **абсолютна** decomposition: (g−a)+max(a−5,0)+(min(5,a)−t). Вона перевірена длякожногоrecord.

Водночас {a['unavoidable_slots_available']+a['avoidable_retrieval_misses']} FN були вC, але позаTOP5. Усі вони не є уникненними ranking mistakes: частина неминуча при ліміті5. Не плутати raw count FN_below_top5 із L_rank, де numerator обмежений oracle min(5,a).
'''
 s+=r'''
## 5. Як називати непокриті еталонні слова

G\C є **непокритими позитивними еталонними одиницями за поточним механізмом генерації**. Це exact coverage shortfall, а не доказ семантичної/програмної помилки. Frozen generator бере YOLO labels, BLIP caption і rule-based context; independent reference охоплює official categories і кілька human captions, тобто інший і ширший опис. Для доказу generator bug потрібен trace: відповідний термін на допустимому input, той самий нормалізатор і правило, яке мало його включити, але не включило. Для detector/caption error потрібна окрема незалежна перевірка. Наявний per-image аналіз сам цього не встановлює.

Назва «втрати candidate formation» прийнятна лише як визначений відносно G математичний coverage gap. Рекомендовано уникати «33890 помилок генерації» без такого уточнення. Пропуски еталона не дорівнюють реальним помилкам ML, а FP щодо G не дорівнюють доведеній нерелевантності слова.

## 6. Матриця з локальними universe

U_i=C_i∪G_i змінюється між records. Агрегація множинно коректна як таблиця record-word events на disjoint union ⨆_i {i}×U_i: TP=S∩G, FP=S\G, FN=G\S, TN=U\(S∪G). Те саме слово на іншому image/CEFR — інша подія.

Таку таблицю можна візуалізувати тільки як **умовну матрицю відповідності автоматичному еталону в локальних candidate/reference universe**, з явним описом universe і incomplete annotations. Це не стандартна глобальна семантична classifier confusion matrix. Негативність еталоном не верифікована для всіх absent words; U залежить від методу (candidate generation), а prevalence іTN — від конструкції universe. Збільшення C нерелевантними/nonpositive словами може збільшитиTN без покращення retrieval. Не використовувати таку TN для тверджень про загальну accuracy/specificity або перевагу rankerів із різнимиC. Немає екстраполяціїTN наанглійськийсловник.

## 7. Перевірка CEFR/frequency coverage

Усі43692 позитивних word occurrences (image×CEFR×word), не43692 різнихlemmas, є івCEFR, івfrequencyCSV. Не знайдено жодногоpositive з відсутнімresource entry; перевірено ресурси і їх sealed SHA-256. Це **випливає з reference-v1** у datasets/ground_truth.py: unknownCEFR та missingfrequency відкидаються ДО розрахунку reference grade. Далі CEFR compatibility може обнулити grade; G включає лишеgrade>0.

Отже100%resource coverage є конструктивною властивістю еталона, не незалежним досягненням словника, не доказом відсутності OOV у реальнійлексиці інеповнотипочатковихannotations. Зафіксований v1 candidate generator не має обов’язкової CEFR candidate-фільтрації; scorer може оцінюватиunknown черезpolicy. Не переносити ресурснуфільтрацію reference нагенератор.

## Рекомендоване формулювання для 4.2.5

«За збереженої множини кандидатів максимально досяжний macro Recall@5 відносно автоматичного еталона становив0.197839, фактичний —0.191841. За повного покриття позитивного еталона кандидатами, але з тим самим лімітомп’яти позицій та convention дляпорожніхеталонів, верхнямежа становила0.704626. Основна частина розриву між цими межами пов’язана з непокритими еталонними одиницями, тоді як залишковий candidate-conditioned retrieval gap становив0.005998. Ці показники є діагностикою еталонного покриття, анеекспертно підтвердженою оцінкою семантичноїправильності».

Не стверджувати, що всіFN єrankingerrors, G\C — proven generation bugs, всіFP — семантично неправильні, TN — глобальні negatives або100%resource coverage доводить повноту словника. Не робити причинних тверджень лише за алгебраїчноюdecomposition.

Відтворення: `.venv-v2/bin/python results/section_4_2_5_recall_methodology_audit/audit.py`. Completed report не перезаписується. Результати точних per-record перевірок: per_record_verified.csv, summary.csv, verification.json. Жодні вихідні experiment artifacts не змінені.
'''
 (OUT/'REPORT_UK.md').write_text(s)
if __name__=='__main__':main()
