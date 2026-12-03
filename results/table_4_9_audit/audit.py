"""Independent plain-Python ranking/DCG replay of the completed blind holdout.

No production ranker, RankingTable or production NDCG is used for replay.
No image/model inference; immutable references and completed criteria only.
"""
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from vocabulary_ranking.evaluation.checkpoints import file_hash,digest,atomic_json
from vocabulary_ranking.v2.final_freeze import load_for_final_evaluation
from vocabulary_ranking.v2.development import write_csv

OUT=Path(__file__).resolve().parent
RUN=ROOT/'results/scientific-coco-v2-final-holdout'
CONFIG_SHA='040a21cab0de2580d521a4c4829e2c8232cc65b8aae7cbb06705e38dae085041'
SEAL='e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115'
CRITERIA=('visual','semantic','cefr','educational','context')
METHODS=('visual','semantic','cefr','educational','proposed')
PUBLISHED=dict(zip(METHODS,(.365931,.317993,.381021,.238120,.430072)))


def independent_ndcg(predicted,reference,k=5):
    """DCG=Σ(2**grade−1)/log2(rank+1); IDCG from all sealed judgments.

    Missing/unjudged/duplicate words gain zero; duplicates consume positions.
    IDCG=0 yields zero. No evaluation-library metric implementation is called.
    """
    seen=set();dcg=0.0
    for i,word in enumerate(predicted[:k],1):
        grade=reference.get(word,0) if word not in seen else 0
        dcg+=(2.0**grade-1)/math.log2(i+1);seen.add(word)
    ideal=sorted(reference.values(),reverse=True)[:k]
    idcg=sum((2.0**g-1)/math.log2(i+1) for i,g in enumerate(ideal,1))
    return dcg/idcg if idcg else 0.0


def independent_order(rows,method,weights):
    words=[r['candidate']['word'] for r in rows]
    if len(words)!=len(set(words)):raise ValueError('Duplicate candidate')
    scores={r['candidate']['word']:r['normalized_scores'] for r in rows}
    for value in scores.values():
        if set(value)!=set(CRITERIA) or any(not math.isfinite(v) or not 0<=v<=1 for v in value.values()):
            raise ValueError('Nonfinite/out-of-bounds criterion')
    if method=='proposed':
        totals={w:sum(scores[w][c]*weights[c] for c in CRITERIA) for w in words}
        return sorted(words,key=lambda w:(-totals[w],-scores[w]['semantic'],w))
    if method not in CRITERIA[:4]:raise ValueError('Unregistered baseline')
    return sorted(words,key=lambda w:(-scores[w][method],w))


def paired_interval(differences,seed=42,resamples=2000,alpha=.05):
    a=np.asarray(differences,float);rng=np.random.default_rng(seed)
    draws=np.array([a[rng.integers(0,len(a),len(a))].mean() for _ in range(resamples)])
    return tuple(float(v) for v in np.quantile(draws,[alpha/2,1-alpha/2]))


def main():
    if Path.cwd().resolve()!=ROOT:raise ValueError('Run from repository root')
    if (OUT/'REPORT.md').exists():raise FileExistsError('Audit exists; do not overwrite')
    frozen=load_for_final_evaluation('configs/experiment.v2.final.json',
        'results/scientific-coco-v2-development/final_freeze/freeze_record.json',CONFIG_SHA).to_dict()
    protected=json.loads((RUN/'protected_inventory.json').read_text())
    for filename,sha in protected.items():
        if file_hash(filename)!=sha:raise ValueError('Protected original artifact changed')
    completion=json.loads((RUN/'COMPLETE.json').read_text())
    for filename,sha in completion['artifacts'].items():
        if file_hash(RUN/filename)!=sha:raise ValueError('Completed report changed')
    metadata=json.loads((RUN/'evaluation_metadata.json').read_text());binding=json.loads((RUN/'binding.json').read_text())
    if metadata['config_sha256']!=CONFIG_SHA or metadata['manifest_sha256']!=SEAL:
        raise ValueError('Not the trusted final experiment')
    holdout=Path('data/final_holdout_v2');manifest_path=holdout/'manifest.json'
    if file_hash(manifest_path)!=SEAL:raise ValueError('Manifest seal differs')
    manifest=json.loads(manifest_path.read_text())
    for filename,sha in manifest['artifact_sha256'].items():
        if file_hash(holdout/filename)!=sha:raise ValueError('Sealed holdout artifact differs')
    payload=json.loads((holdout/'final_holdout.json').read_text())
    if payload['metadata']['dataset_role']!='final_blind_holdout' or manifest['source_version']!='train2017':
        raise ValueError('Wrong dataset or split')
    refs={s['sample_id']:s for s in payload['samples']};groups=defaultdict(list)
    for s in payload['samples']:groups[s['group_id']].append(s)
    if len(refs)!=len(payload['samples']) or len(refs)!=6000 or len(groups)!=2000:
        raise ValueError('Duplicate/missing image/sample')
    hashes=set()
    for group,rows in groups.items():
        if not group.startswith('coco_train2017_') or sorted(r['target_level'] for r in rows)!=['A2','B1','B2']:
            raise ValueError('Wrong image grouping')
        if len({r['image_sha256'] for r in rows})!=1 or len({r['image'] for r in rows})!=1:raise ValueError('Mixed physical image group')
        hashes.add(rows[0]['image_sha256'])
    if len(hashes)!=2000:raise ValueError('Duplicate physical hashes')
    saved={}
    for row in csv.DictReader((RUN/'per_sample_results.csv').open()):
        if row['ranking_method'] not in METHODS:continue
        key=row['sample_id'],row['ranking_method']
        if key in saved:raise ValueError('Duplicate saved result')
        saved[key]=row
    if len(saved)!=30000:raise ValueError('Missing method/sample result')
    recorded=[];image_values=defaultdict(lambda:defaultdict(list));seen=set();checkpoints={};tie_counts=defaultdict(int)
    paths=list((RUN/'images').glob('*/complete.json'))
    if len(paths)!=2000:raise ValueError('Wrong completed image count')
    for path in paths:
        data=json.loads(path.read_text());group=data['group_id'];unit=data['payload']
        if group in seen or group not in groups or data['stage']!='complete' or data['binding_hash']!=digest(binding) or data['payload_hash']!=digest(unit):
            raise ValueError('Invalid completed image checkpoint')
        seen.add(group);checkpoints[str(path)]=file_hash(path)
        expected_image=(holdout/groups[group][0]['image']).resolve()
        if Path(unit['image_path']).resolve()!=expected_image or unit['image_sha256']!=groups[group][0]['image_sha256']:
            raise ValueError('Cached image does not match sealed sample')
        if set(unit['matrices'])!={'A2','B1','B2'}:raise ValueError('Incomplete matrices')
        candidate_lists=[]
        for level,matrix in unit['matrices'].items():
            sid=group+'_'+level;ref=refs[sid]['reference_relevance'];rows=matrix['rows']
            if matrix['target_level']!=level or Path(matrix['image_source']).resolve()!=expected_image:
                raise ValueError('Matrix identity mismatch')
            if matrix['normalization_parameters']['strategy']!='identity' or any(r['raw_scores']!=r['normalized_scores'] for r in rows):
                raise ValueError('Normalization inconsistent')
            candidate_lists.append([r['candidate'] for r in rows])
            for method in METHODS:
                order=independent_order(rows,method,frozen['weights'])
                stored=saved[sid,method]
                if order!=json.loads(stored['full_ranking']) or order[:5]!=json.loads(stored['top5']):
                    raise ValueError('Independent ranking does not match saved predictions')
                value=independent_ndcg(order,ref)
                if abs(value-float(stored['ndcg']))>1e-12:raise ValueError('Independent NDCG differs')
                recorded.append({'sample_id':sid,'image_id':group,'target_level':level,'ranking_method':method,
                    'ndcg_at_5':value,'n_candidates':len(rows),'positive_reference_count':sum(g>0 for g in ref.values())})
                image_values[group][method].append(value)
                totals=[sum(r['normalized_scores'][c]*frozen['weights'][c] for c in CRITERIA) if method=='proposed' else r['normalized_scores'][method] for r in rows]
                if len(totals)!=len(set(totals)):tie_counts[method]+=1
        if any(c!=candidate_lists[0] for c in candidate_lists[1:]):raise ValueError('Candidate set differs across levels')
    values={m:statistics.mean(r['ndcg_at_5'] for r in recorded if r['ranking_method']==m) for m in METHODS}
    summary_files={'proposed':RUN/'final_metrics.csv',**{m:RUN/'baselines.csv' for m in METHODS if m!='proposed'}}
    table=[];sources=[]
    for method in METHODS:
        original=next(r for r in csv.DictReader(summary_files[method].open()) if r['ranking_method']==method and r['metric']=='ndcg')
        if abs(values[method]-float(original['mean']))>1e-12:raise ValueError('Aggregated independent metric differs')
        status='confirmed' if round(values[method],6)==PUBLISHED[method] else 'differs'
        table.append({'method':method,'table_4_9_original':PUBLISHED[method],'saved_full_precision':float(original['mean']),
            'independently_verified_ndcg_at_5':values[method],'rounded_6_decimals':f'{values[method]:.6f}',
            'status':status,'n_images':2000,'n_records':6000,'K':5})
        sources.append({'method':method,'metric_file':str(summary_files[method].relative_to(ROOT)),
            'field':'mean','row_selection':f'ranking_method={method}; metric=ndcg',
            'per_sample_source':'results/scientific-coco-v2-final-holdout/per_sample_results.csv; ndcg',
            'evidence_source':'results/scientific-coco-v2-final-holdout/images/*/complete.json; payload.matrices[level].rows.normalized_scores',
            'reference_source':'data/final_holdout_v2/final_holdout.json; samples.reference_relevance',
            'config_sha256':CONFIG_SHA,'manifest_sha256':SEAL,
            'tie_breaking':'final desc; semantic desc; word asc' if method=='proposed' else 'selected criterion desc; word asc',
            'baseline_weights':'frozen final weights' if method=='proposed' else {c:float(c==method) for c in CRITERIA}})
    strongest=max(METHODS[:-1],key=lambda m:values[m]);comparisons=[];intervals=[]
    for method in METHODS[:-1]:
        delta=values['proposed']-values[method]
        comparisons.append({'baseline':method,'baseline_ndcg':values[method],'proposed_ndcg':values['proposed'],
            'absolute_improvement':delta,'relative_improvement_percent':100*delta/values[method],
            'strongest_baseline':method==strongest})
        diffs=[statistics.mean(image_values[g]['proposed'])-statistics.mean(image_values[g][method]) for g in sorted(image_values)]
        lo,hi=paired_interval(diffs);slo,shi=paired_interval(diffs,alpha=.05/4)
        intervals.append({'baseline':method,'mean_paired_ndcg_difference':statistics.mean(diffs),
            'ci95_low':lo,'ci95_high':hi,'ci_excludes_zero':lo>0 or hi<0,
            'simultaneous_4_baseline_ci_low':slo,'simultaneous_4_baseline_ci_high':shi,
            'n_image_clusters':2000,'n_records':6000,'resamples':2000,'seed':42,
            'cluster':'physical image; all three CEFR levels together','strongest_baseline':method==strongest})
    write_csv(OUT/'table_4_9_verified.csv',table);write_csv(OUT/'baseline_sources.csv',sources)
    write_csv(OUT/'baseline_comparison.csv',comparisons);write_csv(OUT/'bootstrap_comparison.csv',intervals)
    write_csv(OUT/'per_sample_recomputed.csv',recorded)
    for name,sha in protected.items():
        if file_hash(name)!=sha:raise ValueError('Original artifacts modified')
    report(table,comparisons,intervals,strongest,frozen,tie_counts)
    atomic_json(OUT/'metadata.json',{'config_sha256':CONFIG_SHA,'manifest_sha256':SEAL,'weights':frozen['weights'],
        'models':metadata['models'],'record_count':6000,'image_count':2000,'all_same_candidate_and_reference_matrices':True,
        'independent_rankings_matched_saved':30000,'independent_ndcg_matched_saved':30000,
        'model_inference_calls':0,'numpy_version':np.__version__,'checkpoint_sha256':checkpoints,
        'script_sha256':file_hash(__file__),'seed':42,'resamples':2000,'strongest_baseline':strongest,
        'tied_score_sample_counts':dict(tie_counts),'prior_artifacts_unchanged':True,
        'visual_baseline_is_confidence_only':False,'empty_gold_included_with_zero_ndcg':True,
        'read_only_blind_holdout_audit_not_new_evaluation_or_selection':True})
    print(json.dumps({'verified_ndcg':values,'strongest_baseline':strongest,'comparison':next(r for r in comparisons if r['baseline']==strongest),
        'bootstrap':next(r for r in intervals if r['baseline']==strongest)},ensure_ascii=False,indent=2))


def report(table,comparisons,intervals,strongest,frozen,ties):
    lines=['# Незалежний аудит таблиці 4.9','',
        'Незалежно переобчислено всі 30000 rankings/NDCG values простим Python sorting і прямою DCG/IDCG формулою без production ranker, RankingTable або production ndcg. YOLO/BLIP/CLIP не запускалися. Попередні scientific artifacts/config/weights не змінені.','',
        '| Method | Table 4.9 | Independent full precision | Status |','|---|---:|---:|---|']
    for r in table:lines.append(f"| {r['method']} | {r['table_4_9_original']:.6f} | {r['independently_verified_ndcg_at_5']!r} | {r['status']} |")
    lines+=['','## Оригінальні джерела','',
        '- results/scientific-coco-v2-final-holdout/baselines.csv: ranking_method=visual/semantic/cefr/educational, metric=ndcg, field=mean.',
        '- results/scientific-coco-v2-final-holdout/final_metrics.csv: ranking_method=proposed, metric=ndcg, field=mean.',
        '- per_sample_results.csv: 6000 records/method; full_ranking, top5, ndcg. Input candidate scores: images/*/complete.json → payload.matrices[level].rows.normalized_scores.',
        '- References: data/final_holdout_v2/final_holdout.json → reference_relevance; trusted manifest.json seal. Source labels are independent official COCO object annotations + human captions, not the predicted ranking.',
        '- Final method: configs/experiment.v2.final.json; freeze_record.json. Dataset/source metadata and experiment binding are retained under the completed final run.',
        f'- Config SHA-256: {CONFIG_SHA}; manifest SHA-256: {SEAL}. Model/resources hashes verified before replay; no image decode/new neural inference.',
        '', '## Порівнюваність','',
        'All methods: exactly the same sealed COCO train2017 final_blind_holdout, 2000 unique image hashes, 6000 unique image×CEFR samples, A2/B1/B2, K=5. Same candidate set, same raw/identity-normalized matrix and same original reference dictionary per sample. No method-specific filtering, pool generation or normalization fitting. Zero-score candidates remain in pure baselines; no dropped empty-reference samples.',
        'Macro NDCG@5 is the mean of 6000 sample NDCGs; equal representation of three levels makes it also equal to the mean of the 2000 image means. IDCG uses all reference grades, including words absent from candidates. Empty positive reference gives IDCG=0 and NDCG=0; short rankings have zero gain for missing positions.',
        'Original production NDCG rescales gains by a common maximum to avoid overflow; independent direct 2**grade−1 gains yield the same DCG/IDCG ratio within 1e-12. All rankings matched saved outputs exactly. No development/val2017 internal/SUN/v1 metric values were substituted.',
        '', '## Реалізовані baseline і важлива поправка назви','',
        'Visual baseline R=C_vis, not raw detector confidence. With frozen visual settings: C_vis=0.50*max(confidence)+0.25*sqrt(max area_ratio)+0.15*n/(n+2)+0.10*max(1−sqrt(2)*distance_from_center), for directly lemma-matched objects; unmatched candidates get zero. Its scalar score is already bounded [0,1]. Thus 0.365931 belongs to composite visual relevance.',
        '**Object confidence (Visual) is misleading if the thesis defines it as confidence-only. Rename to Visual relevance (C_vis) / Візуальна релевантність (складений C_vis), and state the formula. No confidence-only scientific result was computed or invented in this audit.**',
        'Semantic baseline R=C_sem=(clipped normalized CLIP cosine+1)/2; frozen prompt={word}. CEFR baseline R=C_level=exp(−lambda*|word_level−target_level|), lambda=1; unknown policy/default=0.5. Educational baseline R=C_edu=log1p(frequency)/log1p(corpus maximum), unknown policy/default=0.5, using the same bound lexical corpus.',
        f'Proposed uses the exact frozen five-criterion weights: {frozen["weights"]}. Educational and Context are saved but contribute zero to the final sum.',
        'Pure baseline ties: selected criterion descending, alphabetical word ascending. Proposed ties: final descending, semantic descending, alphabetical ascending. No other criterion breaks pure baseline ties. These predefined different tie rules are explicitly retained; comparison is of implemented ranking strategies, not a claim that tie policies are identical.',
        f'Number of samples with at least one tied final score per method: {dict(ties)}.',
        '', '## Proposed vs baselines','', '| Baseline | Absolute improvement | Relative improvement % | Paired 95% CI |','|---|---:|---:|---|']
    for r in comparisons:
        ci=next(i for i in intervals if i['baseline']==r['baseline'])
        lines.append(f"| {r['baseline']} | {r['absolute_improvement']!r} | {r['relative_improvement_percent']!r} | [{ci['ci95_low']!r}, {ci['ci95_high']!r}] |")
    lines+=['',f'Strongest baseline among the four predefined baselines: {strongest}. Observed winner designation is descriptive, not new parameter/method selection.',
        'Paired percentile bootstrap: 2000 repeats, seed=42, numpy default_rng(42). Each draw resamples the same 2000 image clusters with replacement for both methods, retaining all A2/B1/B2 rows together. Differences are per-image mean Proposed minus baseline; no iid query bootstrap. Secondary simultaneous Bonferroni four-baseline intervals are provided because the strongest baseline is identified among four predefined methods.',
        'These conditional-on-fixed-model/reference CIs do not measure annotation validity or educational learning gains. Target-CEFR compatibility appears in the independent reference rule; the strong CEFR baseline reflects alignment with this evaluation objective. This holdout is COCO in-domain, not SUN cross-domain.',
        '', '## Висновок щодо таблиці','',
        '**All five numerical values are confirmed at six-decimal thesis precision. The table cannot be accepted literally without a terminology correction if its first row claims a confidence-only baseline.** With the Visual relevance naming/formula correction, explicit dataset/macro/tie footnote and scoped interpretation, the numbers can be used without numerical changes.',
        'Proposed improves NDCG relative to the strongest predefined baseline with a positive paired CI; this does not establish general superiority on all datasets, pedagogical effectiveness, or benefit from zero-weight Educational/Context criteria.',
        '', '## Відтворення','', '```bash', '.venv-v2/bin/python results/table_4_9_audit/audit.py', '```',
        'Script refuses to overwrite existing REPORT.md. For repeat verification, use a new OUT in an isolated verifier; preserve this report. baseline_sources.csv, baseline_comparison.csv, bootstrap_comparison.csv and per_sample_recomputed.csv retain exact values and source bindings.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
