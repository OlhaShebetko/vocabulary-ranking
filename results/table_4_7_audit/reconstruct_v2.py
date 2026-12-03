"""Exact cached SUN ranking-metric reconstruction, not a full v2 inference run.

Never instantiate YOLO/BLIP/CLIP. A pinned local linguistic parser verifies
matching equivalence. For the sole changed matching relation, enumerate a
conservative superset of every admissible rank. Fail closed unless all requested
metrics are invariant. Unknown boxes/scores/rankings are never fabricated.
"""
from collections import Counter,defaultdict
import csv
import importlib.util
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.evaluation.checkpoints import atomic_json,digest,file_hash,read_matrix
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
from vocabulary_ranking.v2.final_freeze import load_for_final_evaluation
from vocabulary_ranking.v2.method import SpacyEnglish,V2Config
from vocabulary_ranking.vocabulary.normalization import EnglishLexicalNormalizer
from vocabulary_ranking.v2.development import write_csv

OUT=Path(__file__).resolve().parent
SHA='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
METRICS=('precision','recall','f1','ndcg','map')


def measure(words,reference):
    return (precision_at_k(words,reference,5),recall_at_k(words,reference,5),
        f1_at_k(words,reference,5),ndcg_at_k(words,reference,5),average_precision(words,reference))


def invariant_metrics(words,scores,weights,reference,word,low,high):
    """All other totals/order are fixed; only one score is unknown in [low,high].

    Rank is monotone in this score. Every integer insertion rank between the two
    endpoint ranks is enumerated, including positions unreachable in tied blocks.
    This is a conservative superset, not numerical probing/rounding. If every
    resulting scalar metric tuple is exactly equal, the metrics are known despite
    unknown geometry. Full rankings and the visual score remain undetermined.
    """
    totals={w:sum(scores[w][c]*weights[c] for c in ('visual','semantic','cefr','educational','context')) for w in words}
    def order(value):
        changed=dict(totals)
        changed[word]=sum((value if c=='visual' else scores[word][c])*weights[c]
            for c in ('visual','semantic','cefr','educational','context'))
        return sorted(words,key=lambda w:(-changed[w],-scores[w]['semantic'],w))
    endpoints=(order(low).index(word),order(high).index(word))
    others=sorted((w for w in words if w!=word),key=lambda w:(-totals[w],-scores[w]['semantic'],w))
    results=[]
    for rank in range(min(endpoints),max(endpoints)+1):
        ranking=others[:rank]+[word]+others[rank:]
        results.append(measure(ranking,reference))
    if len(set(results))!=1:
        raise DataLeakageError('Metrics depend on unknown visual geometry; YOLO recovery required')
    return results[0],{'rank_min':min(endpoints)+1,'rank_max':max(endpoints)+1,
        'conservative_rank_positions_tested':len(results),'visual_score_lower_bound':low,
        'visual_score_upper_bound':high,'metrics_invariant':True}


def main():
    if Path.cwd().resolve()!=ROOT:raise ValueError('Run from repository root')
    frozen=load_for_final_evaluation('configs/experiment.v2.final.json',
        'results/scientific-coco-v2-development/final_freeze/freeze_record.json',SHA).to_dict()
    for package,expected in frozen['runtime']['optimization_packages'].items():
        if version(package)!=expected:raise DataLeakageError('Frozen package drift: '+package)
    old=json.loads(Path('results/scientific-coco-sun-v1/final/config.json').read_text())
    if {k:v for k,v in old['experiment_config'].items() if k!='weights'}!={k:v for k,v in frozen['base'].items() if k!='weights'}:
        raise DataLeakageError('Base settings differ beyond final weights')
    if frozen['weights']['context']!=0 or frozen['weights']['educational']!=0:
        raise DataLeakageError('Zero inactive weights required for this proof')
    for name,identity in old['inference']['models'].items():
        expected=frozen['model_identities_revisions_hashes']['models'][name]
        for field in ('model_identifier','revision','weights_sha256','selected_device'):
            if identity[field]!=expected[field]:raise DataLeakageError('Model identity differs: '+name)
    root=Path('results/scientific-coco-sun-v1/checkpoints');binding=json.loads((root/'metadata.json').read_text())
    source_files=('vocabulary/generator.py','vocabulary/normalization.py','context/extraction.py',
        'criteria/visual.py','criteria/semantic.py','criteria/cefr.py','criteria/educational.py',
        'criteria/contextual.py','ranking/ranker.py','ranking/normalization.py','evaluation/metrics.py',
        'datasets/ground_truth.py','vision/preprocessing.py')
    for relative in source_files:
        if file_hash(Path('src/vocabulary_ranking')/relative)!=binding['implementation'].get(relative):
            raise DataLeakageError('Original criterion/reference/metric code changed: '+relative)
    for path,sha in binding['dataset_files'].items():
        if file_hash(path)!=sha:raise DataLeakageError('Source dataset changed: '+path)
    if file_hash('data/splits/dataset_a_split.json')!=binding['split_manifest_sha256']:
        raise DataLeakageError('Original split changed')
    import ijson
    with Path('data/dataset_b.json').open('rb') as stream:metadata=next(ijson.items(stream,'metadata',use_float=True))
    if metadata['dataset_role']!='external_test' or metadata['number_of_samples']!=6000:
        raise DataLeakageError('Wrong Dataset B role/count')
    with Path('data/dataset_b.json').open('rb') as stream:samples=list(ijson.items(stream,'samples.item',use_float=True))
    by_id={s['sample_id']:s for s in samples};groups=defaultdict(list);identities={}
    for sample in samples:
        groups[sample['group_id']].append(sample)
        image=str((Path('data')/sample['image']).resolve())
        identities[image,sample['target_level']]=sample['sample_id']
        if sample['ground_truth']['type']!='sun_scene_label_only' or sample['ground_truth']['version']!='reference-v1':
            raise DataLeakageError('Reference scope changed')
        for path,sha in sample['ground_truth']['resources_sha256'].items():
            if sha!=frozen['lexical_resource_sha256'][path]:raise DataLeakageError('Reference lexical resources differ')
    if len(samples)!=len(by_id) or len(identities)!=6000 or len(groups)!=2000:
        raise DataLeakageError('Duplicate/missing sample/image identities')
    for rows in groups.values():
        if sorted(s['target_level'] for s in rows)!=['A2','B1','B2'] or len({s['image_sha256'] for s in rows})!=1 or len({s['image'] for s in rows})!=1 or len({s['category'] for s in rows})!=1:
            raise DataLeakageError('Invalid image×CEFR grouping')
    if len({rows[0]['image_sha256'] for rows in groups.values()})!=2000:
        raise DataLeakageError('Duplicate physical image hashes')
    categories=Counter(rows[0]['category'] for rows in groups.values())
    if len(categories)!=100 or set(categories.values())!={20}:
        raise DataLeakageError('Expected 100 categories × 20 images')
    coco_sha=set()
    with Path('data/dataset_a.json').open('rb') as stream:
        for s in ijson.items(stream,'samples.item',use_float=True):coco_sha.add(s['image_sha256'])
    if coco_sha & {rows[0]['image_sha256'] for rows in groups.values()}:
        raise DataLeakageError('COCO/SUN hash overlap')
    records={};words=set();cache_checksums={};binding_hash=digest(binding)
    for path in root.glob('*/sample-*.json'):
        data=json.loads(path.read_text());key=data['key'];identity=key['image'],key['target_cefr']
        if identity not in identities:continue
        sid=identities[identity];sample=by_id[sid]
        if sid in records or key['binding_hash']!=binding_hash or data['payload_hash']!=digest(data['matrix']):
            raise DataLeakageError('Duplicate/tampered checkpoint')
        if key['image_sha256']!=sample['image_sha256'] or key['top_k']!=5 or key['options']!={}:
            raise DataLeakageError('Wrong checkpoint input/options')
        if key['pipeline']!=old['pipeline'] or key['inference']!=old['inference']:
            raise DataLeakageError('Checkpoint model/scorer configuration drift')
        matrix=read_matrix(data['matrix'])
        if matrix.target_level.value!=sample['target_level'] or matrix.image_source.resolve()!=Path(key['image']):
            raise DataLeakageError('Criterion matrix identity differs')
        if matrix.normalization_parameters['strategy']!='identity':raise DataLeakageError('Normalization differs')
        for row in matrix.rows:
            if row.raw_scores!=row.normalized_scores:raise DataLeakageError('Identity-normalized scores differ')
        candidates=[r.candidate.word for r in matrix.rows]
        if len(candidates)!=len(set(candidates)):raise DataLeakageError('Duplicate candidate')
        words.update(candidates);records[sid]=data;cache_checksums[str(path)]=file_hash(path)
    if set(records)!=set(by_id):raise DataLeakageError('Missing SUN checkpoint')
    for rows in groups.values():
        sets=[records[s['sample_id']]['matrix']['rows'] for s in rows]
        if any([r['candidate'] for r in group]!=[r['candidate'] for r in sets[0]] for group in sets[1:]):
            raise DataLeakageError('Candidate set differs across CEFR variants')
    import yaml
    class_path=Path(importlib.util.find_spec('ultralytics').origin).parent/'cfg/datasets/coco.yaml'
    classes=yaml.safe_load(class_path.read_text())['names']
    nlp=SpacyEnglish(V2Config(**frozen['context_parameters']));legacy=EnglishLexicalNormalizer();differences=[]
    for word in sorted(words):
        a=legacy.normalize(word);b=nlp.normalize(word)
        for label in classes.values():
            if (len(a)==1 and legacy.normalize(label)==a)!=(len(b)==1 and nlp.normalize(label)==b):
                differences.append((word,label))
    if differences!=[('sign','stop sign')]:raise DataLeakageError('Unanticipated matching changes')
    per_sample=[];proof_rows=[];affected={};known_legacy=[]
    for sid,data in sorted(records.items()):
        sample=by_id[sid];rows=data['matrix']['rows'];candidate_words=[r['candidate']['word'] for r in rows]
        scores={r['candidate']['word']:r['normalized_scores'] for r in rows}
        weights=frozen['weights'];totals={w:sum(scores[w][c]*weights[c] for c in ('visual','semantic','cefr','educational','context')) for w in candidate_words}
        rank=sorted(candidate_words,key=lambda w:(-totals[w],-scores[w]['semantic'],w))
        evidence=[e for e in data['matrix']['context_provenance'] if e['source']=='detector' and e['value']=='stop sign']
        affected_here='sign' in scores and bool(evidence)
        values=measure(rank,sample['reference_relevance']);full_ranking=rank
        if affected_here:
            if scores['sign']['visual']!=0:raise DataLeakageError('Unexpected old sign visual score')
            n=len(evidence);confidence=max(e['confidence'] for e in evidence)
            v=frozen['base']['visual'];count=n/(n+v['count_scale'])
            low=v['weights']['confidence']*confidence+v['weights']['count']*count
            high=min(1.0,low+v['weights']['area']+v['weights']['position'])
            try:values,proof=invariant_metrics(candidate_words,scores,weights,sample['reference_relevance'],'sign',low,high)
            except DataLeakageError:
                atomic_json(OUT/'RECOVERY_REQUIRED.json',{'sample_id':sid,'image':data['key']['image'],
                    'reason':'Metrics are not invariant; pinned YOLO geometry recovery required. No models executed.'})
                raise
            proof_rows.append({'sample_id':sid,'image':data['key']['image'],'target_level':sample['target_level'],**proof})
            affected[data['key']['image']]=sample['image_sha256']
            # The exact metrics are known; the specific full ranking is not.
            full_ranking=[]
        if not all(math.isfinite(x) and 0<=x<=1 for x in values):raise DataLeakageError('Invalid metric')
        per_sample.append({'sample_id':sid,'image_id':sample['group_id'],'target_level':sample['target_level'],
            **dict(zip(METRICS,values)),'ranking_status':'metric_invariant_unknown_geometry' if affected_here else 'exact_cached_active_scores',
            'full_ranking':full_ranking})
        old_totals={w:sum(scores[w][c]*old['experiment_config']['weights'][c] for c in ('visual','semantic','cefr','educational','context')) for w in candidate_words}
        old_rank=sorted(candidate_words,key=lambda w:(-old_totals[w],-scores[w]['semantic'],w))
        known_legacy.append((sid,measure(old_rank,sample['reference_relevance'])))
    saved_old={r['sample_id']:r for r in csv.DictReader(Path('results/scientific-coco-sun-v1/cross_domain_test/per_sample.csv').open()) if r['ranking_method']=='proposed'}
    for sid,values in known_legacy:
        for key,value in zip(('precision','recall','f1','ndcg','average_precision'),values):
            if not math.isclose(value,float(saved_old[sid][key]),abs_tol=1e-12,rel_tol=0):
                raise DataLeakageError('Independent v1 metric replay differs')
    coco_dir=Path('results/table_4_6_audit');coco_meta=json.loads((coco_dir/'v2_reconstruction_metadata.json').read_text())
    if coco_meta['config_sha256']!=SHA or coco_meta['dataset_sha256']!=file_hash('data/dataset_a.json') or coco_meta['split_sha256']!=binding['split_manifest_sha256']:
        raise DataLeakageError('COCO v2 comparison binding differs')
    coco=list(csv.DictReader((coco_dir/'v2_internal_per_sample.csv').open()))
    split=json.loads(Path('data/splits/dataset_a_split.json').read_text())
    if len(coco)!=3000 or {r['sample_id'] for r in coco}!=set(split['internal_test']):
        raise DataLeakageError('COCO comparison is not original internal split')
    coco_values={r['metric']:float(r['internal_test']) for r in csv.DictReader((coco_dir/'table_4_6_v2.csv').open())}
    for metric in METRICS:
        if statistics.mean(float(r[metric]) for r in coco)!=coco_values[metric]:raise DataLeakageError('COCO macro reconstruction differs')
    means={m:statistics.mean(r[m] for r in per_sample) for m in METRICS}
    table=[{'metric':m,'coco_internal_test':coco_values[m],'sun397_external_test':means[m]} for m in METRICS]
    differences=[{'metric':m,'sun_minus_coco':means[m]-coco_values[m],
        'absolute_difference':abs(means[m]-coco_values[m]),
        'relative_difference_percent':100*(means[m]-coco_values[m])/coco_values[m]} for m in METRICS]
    write_csv(OUT/'table_4_7_v2.csv',table);write_csv(OUT/'metric_differences.csv',differences)
    write_csv(OUT/'sun397_v2_per_sample.csv',per_sample);write_csv(OUT/'visual_rank_invariance.csv',proof_rows)
    write_csv(OUT/'affected_images.csv',[{'image':p,'image_sha256':sha} for p,sha in sorted(affected.items())])
    write_csv(OUT/'metrics_by_level.csv',[{'target_level':level,**{m:statistics.mean(r[m] for r in per_sample if r['target_level']==level) for m in METRICS}}
        for level in ('A2','B1','B2')])
    reference_stats={level:{'n_samples':len([s for s in samples if s['target_level']==level]),
        'empty_positive_reference_count':sum(not any(g>0 for g in s['reference_relevance'].values()) for s in samples if s['target_level']==level),
        'mean_positive_reference_size':statistics.mean(sum(g>0 for g in s['reference_relevance'].values()) for s in samples if s['target_level']==level)} for level in ('A2','B1','B2')}
    atomic_json(OUT/'metadata.json',{'config_sha256':SHA,'weights':frozen['weights'],'n_images':2000,'n_samples':6000,'n_categories':100,'images_per_category':20,
        'dataset_metadata':metadata,'dataset_sha256':file_hash('data/dataset_b.json'),'COCO_class_map_sha256':file_hash(class_path),
        'checkpoint_binding_sha256':binding_hash,'cached_files_sha256':cache_checksums,'normalization_differences':differences,
        'v1_source_compatibility_verified':list(source_files),
        'candidate_words_checked':len(words),'object_classes_checked':len(classes),'affected_images':affected,
        'metrics_exact':True,'raw_geometry_and_full_rankings_fully_reconstructed':False,'new_YOLO_BLIP_CLIP_inference_calls':0,
        'inactive_context_not_recomputed':True,'reference_statistics':reference_stats,'scope':'retrospective scene-label retrieval; not broad vocabulary learning validation',
        'COCO_source':str(coco_dir/'table_4_6_v2.csv'),'script_sha256':file_hash(__file__),'old_metric_reconstruction_passed':True,
        'seed':42,'normalization':'identity; no fitting','rank_ties':'final desc, semantic desc, word asc',
        'raw_image_bytes_reaudited':False,'image_hashes_checked_against_cached_inputs':True})
    report(table,differences,reference_stats,len(affected),len(proof_rows),frozen['weights'])
    print('Exact SUN397 ranking metrics reconstructed without YOLO/BLIP/CLIP:',means)
    print('Affected images:',len(affected),'samples with exhaustive rank-invariance proof:',len(proof_rows))


def report(table,differences,stats,n_images,n_samples,weights):
    lines=['# Таблиця 4.7: ретроспективне міждоменне порівняння Proposed v2','',
        'Готових SUN397 Proposed v2 результатів до цього аудиту не було. Відновлено точні запитані ranking metrics без повторного YOLO/BLIP/CLIP. Це не новий повний pipeline inference або нове blind підтвердження.','',
        '| metric | coco_internal_test | sun397_external_test |','|---|---:|---:|']
    for r in table:lines.append(f"| {r['metric']} | {r['coco_internal_test']!r} | {r['sun397_external_test']!r} |")
    lines+=['','| metric | SUN − COCO | Абсолютна різниця | Відносна різниця, % від COCO |','|---|---:|---:|---:|']
    for r in differences:lines.append(f"| {r['metric']} | {r['sun_minus_coco']!r} | {r['absolute_difference']!r} | {r['relative_difference_percent']!r} |")
    lines+=['','## Джерела і перевірки','',
        '- SUN: data/dataset_b.json; results/scientific-coco-sun-v1/checkpoints/metadata.json і 6000 completed sample matrices; cross_domain_test/per_sample.csv для незалежної перевірки відтворення v1.',
        '- COCO: results/table_4_6_audit/table_4_6_v2.csv; v2_internal_per_sample.csv; v2_reconstruction_metadata.json. Всі 3000 sample IDs відповідають original internal_test split. Це val2017, не COCO train2017 blind holdout.',
        f'- Config: configs/experiment.v2.final.json; SHA-256 {SHA}; freeze_record.json перевірено до читання/reconstruction. Точні ваги: {weights}.',
        '- SUN: 2000 унікальних фізичних image paths/hashes, 100 categories × 20, по A2/B1/B2 на image, всього 6000 samples. Role=external_test, K=5. Overlap за записаними SHA-256 із COCO відсутній.',
        '- Всі package/model revision/weight hashes і lexical resource hashes перевірено. Base configs v1/v2 відрізняються лише final weights. Candidate pool frozen v1 з original rule-based context view; генератор/normalizer candidates не змінені. Semantic/CEFR/Educational formulas/config/resources сумісні, identity normalization без fit.',
        '- V2 contextual representation/scorer відрізняються від v1, але C_ctx має рівно нульову вагу й не впливає на ranking metrics. C_edu теж має нульову вагу. Старий raw C_ctx не видається за новий computed v2 C_ctx.',
        '- Перераховано всі 6000 scalar v1 metric vectors і перевірено їх збіг зі збереженими per-sample outputs до переходу на fixed v2 weights.',
        '- Current raw pixels 2000 files не переаудитовувалися; використано hashes початкових image inputs, прив’язаних до кешу та незмінних dataset manifests.',
        '', '## stop sign → sign: чому не потрібен повторний YOLO','',
        f'Порівняно всі candidate слова SUN-кешу з усіма 80 YOLO COCO classes під старою/new visual normalizations. Єдина зміна matching relation: sign / stop sign. Вона стосується {n_images} images / {n_samples} target samples.',
        'Raw DetectedObject/area_ratio у кеші не збережені як структуровані об’єкти. Нормалізовані bbox, однак, присутні текстом у context_provenance.detail. Уточнення попереднього аудиту таблиці 4.6: твердження, що bbox повністю відсутні, було помилковим; тоді текстове поле detail не було враховане. Це не змінює вже отримані COCO метрики, що тут копіюються з перевірених фактичних результатів.',
        'Для таблиці 4.7 геометрію не потрібно декодувати чи переобчислювати: застосовано сильніший консервативний доказ незалежності метрик від усіх допустимих area/position. Confidence і instance count з detector provenance задають нижню межу visual score b=a_conf*max(confidence)+a_count*n/(n+tau). Верхня межа — min(1,b+a_area+a_position). Жодних геометричних значень не вигадувалося.',
        'Всі інші candidate totals фіксовані. Позиція sign монотонна за visual score. Перебрано кожну цілу insertion position між обома крайніми ranks, включно з консервативними tie-block позиціями. В кожному з 15 samples усі п’ять scalar metrics точно однакові для кожної допустимої позиції; округлення для доказу не застосовувалося.',
        'Отже метрики точні, хоча цей скрипт не відновлює точний C_vis(sign) та відповідні повні rankings. У per-sample CSV ці випадки явно позначено metric_invariant_unknown_geometry (геометрія не використовується цим replay), full_ranking залишено порожнім. Не плутати точність metrics із повним відновленням всіх raw v2 scores.',
        '', '## Агрегування і різниця','',
        'Macro mean за 6000 image×CEFR records; кожен рівень має 2000 records. F1 — середнє per-sample F1@5, не F1 від aggregate P/R. MAP — середнє full-ranking AP. Порожній positive reference дає 0 за існуючим протоколом. Відносна різниця=100*(SUN−COCO)/COCO; від’ємне значення означає нижчу SUN metric. Жодного parameter selection/tuning/normalization fitting на SUN або internal_test.',
        '', '## Наукові обмеження','',
        'COCO reference — official object labels + independent human captions. SUN reference — незалежна scene label only (reference-v1), а не повний словник видимих об’єктів/дій. Тому різниця metrics змішує dataset/domain shift із різною шириною і повнотою reference annotations.',
        'SUN scene-reference rule: O=0,H=1; relevance=max(0,1−|CEFR_word−CEFR_target|/2) для resource-covered scene label tokens. Model BLIP/YOLO/CLIP не створювали ground truth. Human validation не вигадується.',
        f'Статистика позитивних reference sets за рівнями: {stats}. Значна частка empty/малих sets і CEFR/resource filtering впливають на macro means; вони залишені в evaluation, не вилучені після перегляду.',
        'Це ретроспективне порівняння вже використаних/діагностованих Dataset A internal_test і Dataset B, а не новий untouched blind experiment. Результати не використовуються для зміни method/config. Висновки обмежені automatic scene-label retrieval, не доказом learning gains або загальної придатності всієї vocabulary.',
        '', '## Відтворення','', '```bash', '.venv-v2/bin/python results/table_4_7_audit/reconstruct_v2.py', '```',
        'Команда не запускає YOLO/BLIP/CLIP. Потрібен тільки існуючий pinned local spaCy для перевірки lexical matching. Невідомі matching зміни, несумісні bindings або неінваріантні метрики блокують точне відновлення. CSV table_4_7_v2.csv, metric_differences.csv, metrics_by_level.csv, sun397_v2_per_sample.csv, visual_rank_invariance.csv та metadata.json зберігають фактичні outputs і provenance.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
