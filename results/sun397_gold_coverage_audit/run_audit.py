"""Read-only gold-coverage sensitivity analysis. No ML or tuning entry point.

All metrics retain the frozen v2 predictions and original reference judgments.
Bootstrap resamples original physical-image frames, applying each fixed record
filter inside every draw. A filtered statistic is a ratio of sums, not an
unweighted average of image means when images retain different numbers of levels.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.evaluation.checkpoints import atomic_json,file_hash,digest
from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.v2.final_freeze import load_for_final_evaluation
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
from vocabulary_ranking.v2.development import write_csv

OUT=Path(__file__).resolve().parent
SHA='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
METRICS=('precision','recall','f1','ndcg','map')
SEED=42
RESAMPLES=2000


def scalar_metrics(ranking,reference):
    return (precision_at_k(ranking,reference,5),recall_at_k(ranking,reference,5),
        f1_at_k(ranking,reference,5),ndcg_at_k(ranking,reference,5),average_precision(ranking,reference))


def validate_groups(rows,expected_records,expected_images):
    if len(rows)!=expected_records or len({r['sample_id'] for r in rows})!=expected_records:
        raise DataLeakageError('Record count or sample ID uniqueness failed')
    groups=defaultdict(list)
    for r in rows:groups[r['image_id']].append(r)
    if len(groups)!=expected_images:raise DataLeakageError('Image count differs')
    for group in groups.values():
        if sorted(r['target_level'] for r in group)!=['A2','B1','B2']:
            raise DataLeakageError('Incomplete/duplicate image×CEFR variants')
        if len({r['image_sha256'] for r in group})!=1:
            raise DataLeakageError('Group has different physical images')
    if len({r['image_sha256'] for r in rows})!=expected_images:
        raise DataLeakageError('Duplicate hash across physical groups')


def nonempty(rows,minimum=1):
    return [r for r in rows if r['positive_gold_count']>=minimum]


def validate_independence(left,right):
    if ({r['sample_id'] for r in left} & {r['sample_id'] for r in right}
            or {r['image_id'] for r in left} & {r['image_id'] for r in right}
            or {r['image_sha256'] for r in left} & {r['image_sha256'] for r in right}):
        raise DataLeakageError('COCO/SUN ID/group/physical hash overlap')


def summary(rows,total_records,**labels):
    n=len(rows)
    return {**labels,'n_records':n,'n_images':len({r['image_id'] for r in rows}),
        'fraction_of_original_records':n/total_records,
        'descriptive_support':'empty' if not n else 'small' if n<30 or len({r['image_id'] for r in rows})<10 else 'adequate',
        **{m:statistics.mean(r[m] for r in rows) if n else None for m in METRICS}}


def cluster_arrays(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['image_id']].append(row)
    keys=sorted(groups);totals=np.zeros((2,len(keys),5));counts=np.zeros((2,len(keys)),int)
    for i,key in enumerate(keys):
        for row in groups[key]:
            values=np.array([row[m] for m in METRICS])
            totals[0,i]+=values;counts[0,i]+=1
            if row['positive_gold_count']>0:totals[1,i]+=values;counts[1,i]+=1
    return keys,totals,counts


def draw_statistics(totals,counts,indices):
    denominator=counts[:,indices].sum(axis=1)
    if (denominator==0).any():raise ValueError('Bootstrap draw has no eligible records; no silent deletion')
    return totals[:,indices].sum(axis=1)/denominator[:,None]


def bootstrap(coco,sun,seed=SEED,resamples=RESAMPLES):
    """Independent cross-dataset draws; paired Full/Non-empty within SUN.

    Original image frames are resampled. After filtering, all eligible CEFR
    rows of a drawn image occur together with its bootstrap multiplicity.
    This includes zero-eligible image clusters, making filtering a fixed rule
    applied to the original sampling frame rather than a new iid record frame.
    """
    ca=cluster_arrays(coco);sa=cluster_arrays(sun)
    streams=np.random.SeedSequence(seed).spawn(2)
    rc,rs=(np.random.default_rng(stream) for stream in streams)
    values=np.empty((resamples,2,2,5))
    for b in range(resamples):
        values[b,0]=draw_statistics(ca[1],ca[2],rc.integers(0,len(ca[0]),len(ca[0])))
        values[b,1]=draw_statistics(sa[1],sa[2],rs.integers(0,len(sa[0]),len(sa[0])))
    return values


def read_and_verify_inputs():
    frozen=load_for_final_evaluation('configs/experiment.v2.final.json',
        'results/scientific-coco-v2-development/final_freeze/freeze_record.json',SHA).to_dict()
    p47=Path('results/table_4_7_audit');p46=Path('results/table_4_6_audit')
    verified=json.loads((p47/'verification.json').read_text())
    for name,sha in verified['outputs_sha256'].items():
        if file_hash(p47/name)!=sha:raise DataLeakageError('Table 4.7 source changed: '+name)
    sun_meta=json.loads((p47/'metadata.json').read_text());coco_meta=json.loads((p46/'v2_reconstruction_metadata.json').read_text())
    if sun_meta['config_sha256']!=SHA or coco_meta['config_sha256']!=SHA or sun_meta['weights']!=frozen['weights']:
        raise DataLeakageError('Not the frozen Proposed v2 configuration')
    if file_hash('data/dataset_b.json')!=sun_meta['dataset_sha256'] or file_hash('data/dataset_a.json')!=coco_meta['dataset_sha256']:
        raise DataLeakageError('Reference datasets changed')
    if file_hash('data/splits/dataset_a_split.json')!=coco_meta['split_sha256']:
        raise DataLeakageError('Original COCO split changed')
    import ijson
    split=json.loads(Path('data/splits/dataset_a_split.json').read_text());internal=set(split['internal_test'])
    if internal & set(split['development']):raise DataLeakageError('Development/internal overlap')
    refs={'COCO':{},'SUN397':{}}
    for dataset,path in (('COCO','data/dataset_a.json'),('SUN397','data/dataset_b.json')):
        with Path(path).open('rb') as stream:
            for sample in ijson.items(stream,'samples.item',use_float=True):
                if dataset=='COCO' and sample['sample_id'] not in internal:continue
                refs[dataset][sample['sample_id']]=sample
    spec=importlib.util.spec_from_file_location('verified_table47',p47/'reconstruct_v2.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Only the rank-invariance helper is used. Its main/inference functions are
    # never called and its complete input bindings were checked above.
    invariant_records={}
    unknown={r['sample_id'] for r in csv.DictReader((p47/'sun397_v2_per_sample.csv').open()) if r['ranking_status']=='metric_invariant_unknown_geometry'}
    qualitative_candidates={}
    sun_by_path={(str((Path('data')/s['image']).resolve()),s['target_level']):sid for sid,s in refs['SUN397'].items()}
    for path,sha in sun_meta['cached_files_sha256'].items():
        if file_hash(path)!=sha:raise DataLeakageError('Original cached SUN evidence changed')
        data=json.loads(Path(path).read_text());key=data['key'];sid=sun_by_path[key['image'],key['target_cefr']]
        qualitative_candidates[sid]={r['candidate']['word']:r for r in data['matrix']['rows']}
        if sid in unknown:invariant_records[sid]=data
    rows_by_dataset={}
    for dataset,file in (('COCO',p46/'v2_internal_per_sample.csv'),('SUN397',p47/'sun397_v2_per_sample.csv')):
        rows=[]
        for raw in csv.DictReader(file.open()):
            sid=raw['sample_id'];sample=refs[dataset][sid];reference=sample['reference_relevance']
            gold=sorted(w for w,g in reference.items() if g>0)
            values=tuple(float(raw[m]) for m in METRICS);ranking=json.loads(raw['full_ranking'])
            if dataset=='SUN397' and sid in unknown:
                data=invariant_records[sid];scores={r['candidate']['word']:r['normalized_scores'] for r in data['matrix']['rows']}
                evidence=[e for e in data['matrix']['context_provenance'] if e['source']=='detector' and e['value']=='stop sign']
                v=frozen['base']['visual'];n=len(evidence)
                low=v['weights']['confidence']*max(e['confidence'] for e in evidence)+v['weights']['count']*n/(n+v['count_scale'])
                high=min(1,low+v['weights']['area']+v['weights']['position'])
                rebuilt,_=module.invariant_metrics(list(scores),scores,frozen['weights'],reference,'sign',low,high)
            else:
                if len(ranking)!=len(set(ranking)):raise DataLeakageError('Duplicate prediction')
                rebuilt=scalar_metrics(ranking,reference)
            if any(not math.isfinite(x) or not 0<=x<=1 for x in values) or any(abs(a-b)>1e-12 for a,b in zip(values,rebuilt)):
                raise DataLeakageError('Saved v2 metric differs from original fixed reference/ranking')
            if not gold and any(values):raise DataLeakageError('Empty gold metrics not all zero')
            rows.append({'dataset':dataset,'sample_id':sid,'image_id':sample['group_id'],'target_level':sample['target_level'],
                'image':str((Path('data')/sample['image']).resolve()),'image_sha256':sample['image_sha256'],
                'category':sample['category'],'positive_gold_count':len(gold),'positive_reference_words':gold,
                '_reference_relevance':dict(reference),
                'has_positive_gold':bool(gold),'full_ranking':ranking,
                'ranking_status':raw.get('ranking_status','exact_recovered_v2_active_scores'),**dict(zip(METRICS,values))})
        validate_groups(rows,3000 if dataset=='COCO' else 6000,1000 if dataset=='COCO' else 2000)
        if {r['sample_id'] for r in rows}!=set(refs[dataset]):raise DataLeakageError('Missing/foreign source records')
        if dataset=='COCO' and set(refs[dataset])!=internal:raise DataLeakageError('Not original internal split')
        rows_by_dataset[dataset]=rows
    validate_independence(rows_by_dataset['COCO'],rows_by_dataset['SUN397'])
    expected=list(csv.DictReader((p47/'table_4_7_v2.csv').open()))
    for row in expected:
        for dataset,column in (('COCO','coco_internal_test'),('SUN397','sun397_external_test')):
            actual=statistics.mean(r[row['metric']] for r in rows_by_dataset[dataset])
            if abs(actual-float(row[column]))>1e-15:raise DataLeakageError('Full mean does not reproduce table 4.7')
    return frozen,rows_by_dataset,qualitative_candidates


def examples(sun,candidates,seed=SEED):
    """Twelve distinct images, fixed-seed sampling of six level/gold strata.

    Five geometry-unreplayed images are excluded only from examples; they remain
    in every quantitative analysis. No qualitative correctness is adjudicated.
    """
    available=[r for r in sun if r['ranking_status']!='metric_invariant_unknown_geometry']
    rng=random.Random(seed);selected={};used=set()
    for level in ('A2','B1','B2'):
        for status in (False,True):
            pool=sorted((r for r in available if r['target_level']==level and r['has_positive_gold']==status and r['image_id'] not in used),key=lambda r:r['sample_id'])
            if len(pool)<2:raise ValueError('Insufficient qualitative stratum')
            for row in rng.sample(pool,2):
                selected[row['image_id']]=level+('_nonempty' if status else '_empty');used.add(row['image_id'])
    output=[]
    for row in sun:
        if row['image_id'] not in selected:continue
        top=row['full_ranking'][:5];gold=set(row['positive_reference_words']);reference=row['_reference_relevance']
        nonpositive=[w for w in top if w not in gold]
        unjudged=[w for w in top if w not in reference]
        explicit_zero=[w for w in top if w in reference and reference[w]==0]
        evidence=[]
        for word in unjudged:
            item=candidates[row['sample_id']][word];sources=item['candidate']['sources']
            if 'object' in sources or 'caption' in sources:
                evidence.append({'word':word,'model_sources':sources,'semantic_score':item['normalized_scores']['semantic']})
        output.append({'image_id':row['image_id'],'image':row['image'],'scene_category':row['category'],
            'target_level':row['target_level'],'selection_stratum':selected[row['image_id']],
            'top5':top,'positive_reference_words':row['positive_reference_words'],'positive_gold_count':row['positive_gold_count'],
            'matched_words':sorted(set(top)&gold),'n_matches':len(set(top)&gold),
            'non_positive_top5_words':nonpositive,'unjudged_top5_words':unjudged,
            'explicit_zero_grade_top5_words':explicit_zero,'potential_semantic_support_model_only':evidence,
            'independent_image_review':'not performed; possible plausibility is not validated correctness'})
    return output


def main():
    if Path.cwd().resolve()!=ROOT:raise ValueError('Run from repository root')
    if (OUT/'REPORT.md').exists():raise FileExistsError('Existing audit outputs are immutable; do not overwrite')
    source_paths=[Path(p) for p in ('configs/experiment.v2.final.json','configs/experiment.v2.final.sha256',
        'data/dataset_a.json','data/dataset_b.json','data/splits/dataset_a_split.json',
        'results/table_4_6_audit/table_4_6_v2.csv','results/table_4_6_audit/v2_internal_per_sample.csv',
        'results/table_4_6_audit/v2_reconstruction_metadata.json','results/table_4_7_audit/metadata.json',
        'results/table_4_7_audit/verification.json','results/table_4_7_audit/table_4_7_v2.csv',
        'results/table_4_7_audit/sun397_v2_per_sample.csv','results/table_4_7_audit/reconstruct_v2.py',
        'src/vocabulary_ranking/evaluation/metrics.py')]
    source_hashes={str(p):file_hash(p) for p in source_paths}
    frozen,data,candidates=read_and_verify_inputs()
    coverage=[];distribution=[];by_count=[];by_level=[];main_rows=[];sample_rows=[]
    for dataset,rows in data.items():
        for level in ('all','A2','B1','B2'):
            subset=rows if level=='all' else [r for r in rows if r['target_level']==level]
            counts=[r['positive_gold_count'] for r in subset];hist=Counter(counts)
            coverage.append({'dataset':dataset,'target_level':level,'n_records':len(subset),
                'n_images':len({r['image_id'] for r in subset}),'empty_positive_reference_records':hist[0],
                'empty_reference_fraction':hist[0]/len(subset),'mean_positive_gold_count':statistics.mean(counts),
                'median_positive_gold_count':statistics.median(counts),'positive_gold_count_distribution':dict(sorted(hist.items()))})
            distribution.extend({'dataset':dataset,'target_level':level,'positive_gold_count':n,'n_records':freq,
                'record_fraction':freq/len(subset)} for n,freq in sorted(hist.items()))
            for label,filtered in (('Full',subset),('Non-empty',nonempty(subset))):
                result=summary(filtered,len(rows),dataset=dataset,subset=label,target_level=level)
                if level=='all':main_rows.append(result)
                else:by_level.append(result)
        for minimum in (1,2,3,5):
            by_count.append(summary(nonempty(rows,minimum),len(rows),dataset=dataset,minimum_positive_words=minimum))
        for row in rows:sample_rows.append({k:v for k,v in row.items() if k!='full_ranking' and not k.startswith('_')})
    lookup={(r['dataset'],r['subset']):r for r in main_rows}
    # Exactly zero excluded metrics implies dilution identity; this does not
    # imply empty references are scientifically incorrect or a causal effect.
    for dataset in data:
        full=lookup[dataset,'Full'];ne=lookup[dataset,'Non-empty'];q=ne['n_records']/full['n_records']
        for m in METRICS:
            if abs(full[m]-q*ne[m])>1e-15:raise ValueError('Zero-dilution identity failed')
    print('Inputs validated; all full metrics reproduce table 4.7. Image-cluster bootstrap running.',flush=True)
    boots=bootstrap(data['COCO'],data['SUN397'])
    interval_rows=[];changes=[]
    for d,dataset in enumerate(('COCO','SUN397')):
        for s,label in enumerate(('Full','Non-empty')):
            for j,m in enumerate(METRICS):
                lo,hi=np.quantile(boots[:,d,s,j],[.025,.975])
                interval_rows.append({'comparison':dataset+' '+label,'statistic':'macro_mean','metric':m,
                    'estimate':lookup[dataset,label][m],'ci95_low':float(lo),'ci95_high':float(hi),
                    'bootstrap_original_images':len({r['image_id'] for r in data[dataset]}),'seed':SEED,'resamples':RESAMPLES})
    comparisons=[('COCO Full → SUN397 Full',(0,0),(1,0)),
        ('COCO Non-empty → SUN397 Non-empty',(0,1),(1,1)),
        ('SUN397 Full → SUN397 Non-empty',(1,0),(1,1))]
    for name,left,right in comparisons:
        datasets=('COCO','SUN397');subsets=('Full','Non-empty')
        l=lookup[datasets[left[0]],subsets[left[1]]];r=lookup[datasets[right[0]],subsets[right[1]]]
        for j,m in enumerate(METRICS):
            delta=r[m]-l[m];relative=100*delta/l[m]
            changes.append({'comparison':name,'metric':m,'left':l[m],'right':r[m],
                'right_minus_left':delta,'absolute_difference':abs(delta),'relative_change_percent':relative,
                'left_n_records':l['n_records'],'right_n_records':r['n_records'],
                'left_n_images':l['n_images'],'right_n_images':r['n_images']})
            boot_delta=boots[:,right[0],right[1],j]-boots[:,left[0],left[1],j]
            boot_base=boots[:,left[0],left[1],j]
            if (boot_base==0).any():raise ValueError('Undefined relative bootstrap denominator')
            for label,array,estimate in (('signed_difference',boot_delta,delta),('absolute_difference',np.abs(boot_delta),abs(delta)),
                ('relative_change_percent',100*boot_delta/boot_base,relative)):
                lo,hi=np.quantile(array,[.025,.975])
                interval_rows.append({'comparison':name,'statistic':label,'metric':m,'estimate':estimate,
                    'ci95_low':float(lo),'ci95_high':float(hi),'bootstrap_original_images':'independent 1000 COCO / 2000 SUN' if left[0]!=right[0] else 'paired same 2000 SUN draws',
                    'seed':SEED,'resamples':RESAMPLES})
    qualitative=examples(data['SUN397'],candidates)
    write_csv(OUT/'coverage_summary.csv',coverage);write_csv(OUT/'gold_count_distribution.csv',distribution)
    write_csv(OUT/'metrics_full_vs_nonempty.csv',main_rows);write_csv(OUT/'metrics_by_gold_count.csv',by_count)
    write_csv(OUT/'metrics_by_cefr.csv',by_level);write_csv(OUT/'bootstrap_intervals.csv',interval_rows)
    write_csv(OUT/'metric_changes.csv',changes);write_csv(OUT/'qualitative_examples.csv',qualitative)
    write_csv(OUT/'per_sample_gold_coverage.csv',sample_rows)
    if any(file_hash(p)!=sha for p,sha in source_hashes.items()):raise DataLeakageError('Source artifacts changed')
    report(main_rows,coverage,by_count,changes,interval_rows)
    atomic_json(OUT/'metadata.json',{'created_at':datetime.now(timezone.utc).isoformat(),'config_sha256':SHA,
        'weights':frozen['weights'],'K':5,'seed':SEED,'resamples':RESAMPLES,'numpy_version':np.__version__,
        'bootstrap_cluster':'original physical image; all retained CEFR variants together; ratio of sums after filtering',
        'cross_dataset_bootstrap':'independent image draws','within_SUN_bootstrap':'paired same original image draws',
        'source_sha256':source_hashes,'audit_script_sha256':file_hash(__file__),
        'new_neural_inference_calls':0,'reference_or_predictions_modified':False,
        'full_metric_reconstruction_passed':True,'zero_dilution_identity_passed':True,
        'records':{k:len(v) for k,v in data.items()},'qualitative_images':len({r['image_id'] for r in qualitative}),
        'ranking_invariance_samples_verified':15,'descriptive_sufficient_size_rule':'at least 30 records and 10 images; empty groups unestimated',
        'interpretation':'post-hoc reference-coverage sensitivity, not causal attribution or method selection'})
    atomic_json(OUT/'COMPLETE.json',{'source_artifacts_unchanged':True,
        'outputs_sha256':{p.name:file_hash(p) for p in OUT.iterdir() if p.is_file() and p.name!='COMPLETE.json' and p.suffix!='.log'}})
    print(json.dumps(main_rows,ensure_ascii=False,indent=2),flush=True)


def report(main_rows,coverage,by_count,changes,intervals):
    lines=['# Контрольний аналіз покриття позитивних еталонів','',
        'Це post-hoc sensitivity analysis з незмінними Proposed v2, rankings, K=5, original references та weights. Жодного YOLO/BLIP/CLIP, tuning, selection або переписування попередніх результатів. Фільтрація змінює оцінювану популяцію; не є причинним експериментом.','',
        '| Вибірка | Records | Images | Частка records | P@5 | R@5 | F1@5 | NDCG@5 | MAP |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in main_rows:lines.append('| '+row['dataset']+' '+row['subset']+' | '+str(row['n_records'])+' | '+str(row['n_images'])+' | '+f"{row['fraction_of_original_records']:.6f}"+' | '+' | '.join(f'{row[m]:.8f}' for m in METRICS)+' |')
    lines+=['','## Джерела і перевірка v2','',
        '- refs: data/dataset_a.json, тільки sample IDs original internal_test split; data/dataset_b.json, роль external_test, незалежні SUN scene labels. COCO train2017 blind holdout не використано.',
        '- rankings/metrics: results/table_4_6_audit/v2_internal_per_sample.csv і v2_reconstruction_metadata.json; results/table_4_7_audit/sun397_v2_per_sample.csv, metadata.json, verification.json, visual_rank_invariance.csv.',
        f'- configs/experiment.v2.final.json SHA-256 {SHA}; freeze_record, source hashes, original split/dataset hashes і frozen bindings перевірено до аналізу. Точні weights залишені незмінними.',
        '- Усі Full means відтворюють table_4_7_v2.csv до 1e-15. Scalar functions перевірили 3000 COCO та 5985 SUN exact rankings; для 15 SUN records повторено exhaustive rank-invariance proof з verified cache і fixed weights. V1 metric results не підставлялися замість v2.',
        '- Невідновлені точні ranking positions для 15 SUN records не перешкоджають scalar metrics і gold filtering. Ці records не вилучено з quantitative analysis; лише їх 5 images не використано для прикладів, щоб не вигадувати TOP-5.',
        '- Sample IDs, 3 CEFR variants/image, counts 3000/1000 та 6000/2000, uniqueness hashes і відсутність cross-dataset hash overlap перевірено. Current raw image pixels не переглядалися/не переаудитовувалися.',
        '', '## Порожній позитивний еталон','',
        'Позитивний gold — тільки relevance > 0; непорожня dictionary з усіма нульовими grades теж є empty positive gold. Поточні metrics.py визначають всі 5 metrics як 0: P@5 має 0 hits/5; R@5=0 при |Rel|=0; F1=0 при P+R=0; NDCG=0 при IDCG=0; AP=0 при |Rel|=0. Full macro means включають ці нулі.',
        'Non-empty включає тільки records з positive_gold_count >=1, не images цілком. Один image може зберегти 1/2/3 levels. F1 — mean individual F1@5, MAP — mean full-ranking AP, відсутні rank positions не заповнюються вигаданими словами.',
        '', '| Dataset / CEFR | Records | Empty | Empty fraction | Mean gold | Median gold |','|---|---:|---:|---:|---:|---:|']
    for row in coverage:lines.append(f"| {row['dataset']} / {row['target_level']} | {row['n_records']} | {row['empty_positive_reference_records']} | {row['empty_reference_fraction']:.6f} | {row['mean_positive_gold_count']:.6f} | {row['median_positive_gold_count']} |")
    lines+=['','Повні гістограми positive word counts — gold_count_distribution.csv; JSON distribution також є в coverage_summary.csv.','',
        '## Підмножини ≥1/2/3/5 позитивних слів','',
        'Прозора descriptive support rule: >=30 records та >=10 images. Small groups, якщо є, мають descriptive means із позначкою small; empty groups мають порожні metric cells, не вигадані нулі. Для thresholds не виконувався method selection.','',
        '| Dataset | Min gold | Records | Images | Support | NDCG@5 | MAP |','|---|---:|---:|---:|---|---:|---:|']
    for row in by_count:lines.append(f"| {row['dataset']} | {row['minimum_positive_words']} | {row['n_records']} | {row['n_images']} | {row['descriptive_support']} | {row['ndcg'] if row['ndcg'] is not None else 'NA'} | {row['map'] if row['map'] is not None else 'NA'} |")
    lines+=['','Усі п’ять means для цих thresholds — metrics_by_gold_count.csv; Full/Non-empty за A2/B1/B2 — metrics_by_cefr.csv.','',
        '## Bootstrap і зміни','',
        'Percentile 95% CI; seed=42; 2000 repeats; numpy SeedSequence(42) з двома незалежними streams. Ресемплінг original physical image frames (1000 COCO / 2000 SUN), не CEFR records. Всі 3 variants обраного image переносяться разом; fixed gold filter застосовується всередині кожного draw. Non-empty mean=sum retained metric totals/sum retained record counts, не unweighted mean image means. Images з 0 eligible levels залишаються в original sampling frame.',
        'COCO versus SUN — independent bootstrap draws, не помилкове pair matching images між datasets. SUN Full versus Non-empty — paired ті самі image draws, щоб врахувати залежність обох estimands. CI є descriptive conditional-on-fixed-method/reference intervals; без superiority, equivalence або причинних заяв. Multiplicity correction не виконувалася для exploratory sensitivity comparisons.',
        '', '| Comparison | Metric | Signed Δ | Relative Δ, % | 95% CI signed Δ |','|---|---|---:|---:|---|']
    for row in changes:
        ci=next(r for r in intervals if r['comparison']==row['comparison'] and r['metric']==row['metric'] and r['statistic']=='signed_difference')
        lines.append(f"| {row['comparison']} | {row['metric']} | {row['right_minus_left']:.8f} | {row['relative_change_percent']:.4f} | [{ci['ci95_low']:.8f}, {ci['ci95_high']:.8f}] |")
    lines+=['','Signed change=right−left; relative=100*(right−left)/left; absolute magnitude=abs(right−left). metric_changes.csv зберігає full precision; bootstrap_intervals.csv містить mean CIs та signed/absolute/relative difference CIs.','',
        '## Інтерпретація без причинного перебільшення','',
        'Оскільки виключені empty-gold records мають рівно нульові metrics, арифметично M_Full=q*M_Nonempty для кожної metric, де q — частка non-empty records. Це identity нульового dilution, а не доказ, що порожні references були помилковими або що filtering виправив method.',
        'Empty/non-empty status визначається original annotations, lexical coverage і target CEFR. Відбір змінює CEFR composition, scene mixture та reference cardinality; це інша оцінювана популяція. Результати non-empty не замінюють primary Full таблицю 4.7.',
        'Непорожній еталон не означає повний еталон. COCO має objects + human captions; SUN — scene-label-only judgments. Після фільтрації не зникає відмінність їх annotation scope, і різниця між domains не є чистою causal generalization loss. Learning gains, broad vocabulary relevance та correctness unjudged words не доведені.',
        '', '## Приклади','',
        '12 distinct SUN images, 36 image×level rows. Fixed seed=42; 2 images у кожній level × empty/non-empty selection stratum, без повтору image IDs. Для обраних images показано всі 3 levels; категорія, TOP-5, positive words і exact match counts збережені у qualitative_examples.csv.',
        'non_positive_top5_words — слова поза positive gold. unjudged_top5_words відсутні у всій reference dictionary; explicit_zero_grade_top5_words мають явний grade=0 і не видаються за невідомі judgments. potential_semantic_support_model_only позначає лише unjudged detector/caption model provenance і CLIP score без нового threshold. Це лише можливі кандидати для незалежної перевірки; жодне слово не оголошено правильно релевантним. Images не переглядав independent annotator у цьому аудиті, references не relabelled.',
        '', '## Відтворюваність','',
        'metadata.json містить hashes джерел, frozen weights, seed/resamples, script і sampling rules. per_sample_gold_coverage.csv містить всі 9000 original records і 5 незмінних metric values, positive counts/status/words. COMPLETE.json seals результати; script refuses overwrite existing REPORT.md.',
        'Для незалежного контрольного аналізу можна запускати saved script у новому окремому audit location, зберігши ROOT; поточну директорію не перезаписувати. Synthetic tests у test_audit.py не відкривають реальні images, caches або models.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
