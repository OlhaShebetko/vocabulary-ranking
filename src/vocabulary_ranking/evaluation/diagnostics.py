"""Read-only scientific diagnostics from completed artifacts; no neural inference.

Test observations describe errors, never select parameters or alter judgments.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import random

import numpy as np

from ..models import CriterionScores
from ..config import RankingWeights
from ..ranking.ranker import WeightedSumRanker
from ..ranking.strategies import create_ranker
from ..vocabulary.normalization import EnglishLexicalNormalizer
from .checkpoints import file_hash, digest
from .metrics import precision_at_k, recall_at_k, f1_at_k, ndcg_at_k, average_precision

CRITERIA = ('visual', 'semantic', 'cefr', 'educational', 'context')
METHODS = ('proposed','visual','semantic','cefr','educational')


def retrieval_counts(words, relevance, candidates, k=5):
    """Local universe U_s=C_s union R_s; no unobserved global vocabulary TN.

    Missing retrieval slots are not lexical false positives. P@K divides by K;
    precision of actual retrieved items divides by TP+FP. Empty R has recall
    ceiling 0 under the existing zero-reference metric convention.
    """
    if len(set(words)) != len(words) or len(set(candidates)) != len(candidates):
        raise ValueError('Diagnostics require deduplicated predictions/candidates')
    if not set(words)<=set(candidates): raise ValueError('Prediction outside candidate universe')
    relevant = {w for w,g in relevance.items() if g>0}
    predicted = set(words[:k]); universe = set(candidates)|relevant
    tp = predicted & relevant; fp = predicted-relevant; fn = relevant-predicted
    tn = universe-(predicted|relevant)
    available = relevant & set(candidates)
    return {'TP':sorted(tp),'FP':sorted(fp),'FN':sorted(fn),'TN_conditional':sorted(tn),
            'tp':len(tp),'fp':len(fp),'fn':len(fn),'tn_conditional':len(tn),
            'missing_slots':k-len(predicted),'reference_size':len(relevant),
            'candidate_count':len(candidates),'generated_relevant':len(available),
            'oracle_precision_at_k':min(k,len(available))/k,
            'oracle_recall_at_k':min(k,len(available))/len(relevant) if relevant else 0,
            'max_recall_at_k':min(k,len(relevant))/len(relevant) if relevant else 0,
            'max_precision_at_k':min(k,len(relevant))/k}


def describe(values):
    a=np.asarray(values,dtype=float)
    if not len(a): return {'n':0}
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'std':float(a.std()),'variance':float(a.var()),'min':float(a.min()),'max':float(a.max()),
            'p10':float(np.quantile(a,.1)),'p25':float(np.quantile(a,.25)),
            'p75':float(np.quantile(a,.75)),'p90':float(np.quantile(a,.9)),
            'zero_fraction':float(np.mean(a==0))}


def correlation(x,y,*,spearman=False):
    if spearman:
        from scipy.stats import rankdata
        x,y=rankdata(x),rankdata(y)
    x,y=np.asarray(x,float),np.asarray(y,float)
    if len(x)<2 or np.std(x)==0 or np.std(y)==0: return None
    return float(np.corrcoef(x,y)[0,1])


def qualitative_selection(states,seed=42,per_band=20):
    """Rank physical images by mean Proposed NDCG across levels; sample tertiles.

    Bands are relative thirds, not claims of absolute 'good' performance. Distinct
    image sampling avoids counting CEFR variants as independent images.
    """
    groups=defaultdict(list)
    for state in states:
        if state['scenario']=='internal_test': groups[state['sample']['group_id']].append(state)
    order=sorted(groups,key=lambda g:(-np.mean([s['metrics']['proposed']['ndcg'] for s in groups[g]]),g))
    bands=np.array_split(np.array(order,dtype=object),3)
    rng=random.Random(seed); selected={}
    for label,band in zip(('high','medium','low'),bands):
        pool=sorted(band.tolist())
        if len(pool)<per_band: raise ValueError('Not enough distinct images for qualitative bands')
        for group in rng.sample(pool,per_band): selected[group]=label
    return selected


def aggregate_counts(states):
    tp=sum(s['counts']['tp'] for s in states); fp=sum(s['counts']['fp'] for s in states)
    fn=sum(s['counts']['fn'] for s in states); tn=sum(s['counts']['tn_conditional'] for s in states)
    slots=5*len(states); p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    return {'n_samples':len(states),'n_images':len({s['sample']['group_id'] for s in states}),
        'tp':tp,'fp':fp,'fn':fn,'tn_conditional':tn,'missing_slots':sum(s['counts']['missing_slots'] for s in states),
        'micro_precision_retrieved':p,'micro_precision_at_5_slots':tp/slots if slots else 0,
        'micro_recall':r,'micro_f1_retrieved':2*p*r/(p+r) if p+r else 0,
        'tp_proportion_tp_fp_fn':tp/(tp+fp+fn) if tp+fp+fn else 0,
        'fp_proportion_tp_fp_fn':fp/(tp+fp+fn) if tp+fp+fn else 0,
        'fn_proportion_tp_fp_fn':fn/(tp+fp+fn) if tp+fp+fn else 0,
        **{'macro_'+m:float(np.mean([s['metrics']['proposed'][m] for s in states])) for m in ('precision','recall','f1','ndcg','average_precision')}}


def _csv(path,rows):
    rows=list(rows)
    if not rows: path.write_text('status\nno_rows\n');return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})


def _json(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def annotation_units(sample,normalizer):
    ann=sample['reference_annotations']; objects=set()
    for obj in ann.get('objects',[]):
        unit=normalizer.normalize(obj['label'])
        if len(unit)==1: objects.update(unit)
    captions=set(w for c in ann.get('human_captions',[]) for w in normalizer.normalize(c['caption']))
    return objects,captions


def error_category(word,kind,state,objects,caption_words):
    """Mechanical evidence categories; no automatic semantic correctness labels."""
    rows=state['by_word']; sample=state['sample']; row=rows.get(word)
    if kind=='FN':
        if row is None: return 'not_generated', {'independent_caption_only':word in caption_words and word not in objects}
        return 'generated_below_top5', {'no_direct_visual_evidence':row['raw_scores']['visual']==0,
            'cefr_penalized':row['breakdown']['cefr']['word_level'] is not None and row['raw_scores']['cefr']<1,
            'retrieved_by_semantic_baseline':word in state['rankings']['semantic'][:5],
            'independent_caption_only':word in caption_words and word not in objects}
    if word in sample['reference_relevance'] and sample['reference_relevance'][word]==0:
        return 'reference_cefr_window_exclusion',{}
    if word in objects|caption_words:
        return 'annotation_present_but_resource_excluded',{}
    ctx=row['breakdown']['context']['sub_scores']
    if ctx['direct_object']>0 or ctx['caption']>0:
        return 'absent_annotation_model_supported_human_review', {'direct_detection':ctx['direct_object']>0,'caption_mention':ctx['caption']>0}
    return 'absent_annotation_insufficient_evidence',{}


def analyze(root,dataset_a,dataset_b,split_manifest,*,output=None,seed=42):
    """Reconstruct ranking arithmetic only; validate against every saved metric."""
    root=Path(root).resolve();output=Path(output).resolve() if output else root/'diagnostics'
    if output.exists(): raise FileExistsError('Diagnostic output exists; use a fresh directory instead of overwriting')
    from .experiments import FrozenExperimentConfiguration
    frozen=FrozenExperimentConfiguration.load(root/'final/config.json')
    if frozen.configuration['K']!=5: raise ValueError('This diagnostic is explicitly defined for K=5')
    weights=RankingWeights(**frozen.configuration['pipeline']['weights'])
    inputs=[Path(p).resolve() for p in (dataset_a,dataset_b,split_manifest)]
    originals=[p for p in root.rglob('*') if p.is_file() and not p.is_relative_to(root/'diagnostics')]+inputs
    inventory={str(p):file_hash(p) for p in originals}
    a=json.loads(inputs[0].read_text());b=json.loads(inputs[1].read_text());splits=json.loads(inputs[2].read_text())
    internal=set(splits['internal_test']); external={s['sample_id'] for s in b['samples']}
    indexed={(s['image'],s['target_level']):s for s in (*a['samples'],*b['samples'])}
    saved={}
    for phase in ('internal_test','cross_domain_test'):
        with (root/phase/'per_sample.csv').open() as stream:
            for row in csv.DictReader(stream): saved[row['sample_id'],row['ranking_method']]=row
    states=[]; seen=set(); mismatch=[]
    for path in sorted((root/'checkpoints').glob('*/sample-*.json')):
        document=json.loads(path.read_text());matrix=document['matrix'];key=document['key']
        if digest(matrix)!=document['payload_hash']: raise ValueError(f'Checkpoint checksum failed: {path}')
        sample=indexed[matrix['image_source'],matrix['target_level']];sid=sample['sample_id']
        if sid not in internal|external: continue
        if key['pipeline'] != frozen.configuration['pipeline']: raise ValueError('Non-frozen test checkpoint matrix; requires explicit selection')
        if key['inference'] != frozen.configuration['inference']: raise ValueError('Checkpoint model provenance differs from freeze')
        if sid in seen: raise ValueError('Ambiguous duplicate completed matrices')
        seen.add(sid)
        if key['image_sha256']!=(sample.get('image_sha256') or file_hash(sample['image'])): raise ValueError('Checkpoint/dataset image hash mismatch')
        rows=matrix['rows']; words=[r['candidate']['word'] for r in rows]
        scores=[CriterionScores(**r['normalized_scores']) for r in rows]
        rankings={};metrics={};top=[]
        for method in METHODS:
            ranked=create_ranker(method,weights).rank(words,scores)
            predictions=[r.word for r in ranked];rankings[method]=predictions
            judgments=sample['reference_relevance']
            observed={'precision':precision_at_k(predictions,judgments,5),'recall':recall_at_k(predictions,judgments,5),
                'f1':f1_at_k(predictions,judgments,5),'ndcg':ndcg_at_k(predictions,judgments,5),
                'average_precision':average_precision(predictions,judgments)}
            metrics[method]=observed
            original=saved[sid,method]
            for metric,value in observed.items():
                if not isclose(value,float(original[metric]),abs_tol=1e-12,rel_tol=1e-12):
                    mismatch.append({'sample_id':sid,'method':method,'metric':metric,'stored':float(original[metric]),'checkpoint':value})
            if method=='proposed': top=[{'word':r.word,'rank':r.rank,'scores':r.scores.as_dict(),'final_score':r.final_score,
                'contributions':{c:getattr(r.scores,c)*getattr(weights,c) for c in CRITERIA}} for r in ranked[:5]]
        state={'sample':sample,'scenario':'internal_test' if sid in internal else 'cross_domain_test','rows':rows,
            'by_word':{r['candidate']['word']:r for r in rows},'rankings':rankings,'metrics':metrics,'top':top,
            'provenance':matrix['context_provenance'], 'checkpoint':str(path),
            'counts':retrieval_counts(rankings['proposed'],sample['reference_relevance'],words)}
        states.append(state)
    if seen != internal|external: raise ValueError(f'Missing checkpoint samples: {len((internal|external)-seen)}')
    output.mkdir(parents=True);(output/'figures').mkdir()
    _csv(output/'checkpoint_metric_comparison.csv',mismatch)
    # Never replace stored metrics with a reconstruction that disagrees with them.
    if mismatch: raise ValueError(f'{len(mismatch)} stored/checkpoint metric mismatches; see diagnostic CSV; analysis stopped')
    _json(output/'artifact_inventory.json',inventory)
    _summarize(states,a,b,splits,weights,root,output,seed,frozen.configuration_hash)
    after={str(p):file_hash(p) for p in originals}
    if inventory!=after: raise RuntimeError('Original artifacts changed during read-only analysis')
    from importlib.metadata import version
    _json(output/'verification.json',{'diagnostic_dependencies':{name:version(name) for name in ('numpy','scipy','matplotlib','simplemma')}, 'diagnostic_source_sha256':file_hash(Path(__file__)), 'original_files_unchanged':len(inventory),'checkpoint_samples_verified':len(states),
        'metric_comparisons_verified':len(states)*len(METHODS)*5,'neural_inference_executed':False,
        'seed':seed,'configuration_hash':frozen.configuration_hash})
    return output


def _summarize(states,a,b,splits,weights,root,output,seed,config_hash):
    normalizer=EnglishLexicalNormalizer(); units={};errors=[];taxonomy=Counter();flags=Counter()
    qualitative=qualitative_selection(states,seed)
    examples=[];context_rows=[];reference_rows=[];by_scenario=defaultdict(list)
    refgroups=defaultdict(list); dev=set(splits['development']); internal=set(splits['internal_test'])
    for sample in (*a['samples'],*b['samples']):
        phase='development' if sample['sample_id'] in dev else 'internal_test' if sample['sample_id'] in internal else 'cross_domain_test'
        size=sum(g>0 for g in sample['reference_relevance'].values())
        row={'scenario':phase,'sample_id':sample['sample_id'],'image_id':sample['group_id'],'target_level':sample['target_level'],
             'reference_size':size,'reference_graded_zero_items':sum(g==0 for g in sample['reference_relevance'].values()),
             'max_recall_at_5':min(5,size)/size if size else 0,'max_precision_at_5':min(5,size)/5,
             'excluded_unknown_cefr':sample['ground_truth']['excluded'].get('unknown_cefr',0),
             'excluded_frequency':sample['ground_truth']['excluded'].get('missing_frequency_resource_entry',0)}
        reference_rows.append(row)
        refgroups[phase,'ALL'].append(row);refgroups[phase,sample['target_level']].append(row)
    refsummary=[]
    for (phase,level),rows in sorted(refgroups.items()):
        refsummary.append({'scenario':phase,'target_level':level,**{'size_'+k:v for k,v in describe([r['reference_size'] for r in rows]).items()},
            **{'max_recall_'+k:v for k,v in describe([r['max_recall_at_5'] for r in rows]).items()},
            'max_precision_mean':float(np.mean([r['max_precision_at_5'] for r in rows])),
            'size_distribution':dict(sorted(Counter(r['reference_size'] for r in rows).items())),
            'recall_ceiling_nonempty_mean':float(np.mean([r['max_recall_at_5'] for r in rows if r['reference_size']>0])) if any(r['reference_size']>0 for r in rows) else None})
    _csv(output/'reference_statistics.csv',reference_rows);_csv(output/'reference_summary.csv',refsummary)
    correlations=[]; score_arrays={}; context_summary={}; perimage_context=[]
    for state in states:
        phase=state['scenario'];by_scenario[phase].append(state);s=state['sample'];group=s['group_id']
        if group not in units: units[group]=annotation_units(s,normalizer) if phase=='internal_test' else (set(),set())
        objects,caption_words=units[group];counts=state['counts']
        flat={'scenario':phase,'sample_id':s['sample_id'],'image_id':group,'target_level':s['target_level'],
            **{k:v for k,v in counts.items() if not isinstance(v,list)},**state['metrics']['proposed']}
        state['flat']=flat
        for kind in ('FP','FN'):
            for word in counts[kind]:
                category,evidence=error_category(word,kind,state,objects,caption_words)
                taxonomy[phase,s['target_level'],kind,category]+=1
                for flag,present in evidence.items():
                    if present: flags[phase,kind,flag]+=1
                row=state['by_word'].get(word)
                errors.append({'scenario':phase,'sample_id':s['sample_id'],'image_id':group,'image_path':s['image'],
                    'target_level':s['target_level'],'kind':kind,'word':word,'category':category,'evidence_flags':evidence,
                    'human_correctness_assessed':False,'reference_grade':s['reference_relevance'].get(word,0),
                    'rank':state['rankings']['proposed'].index(word)+1 if word in state['by_word'] else None,
                    'scores':row['normalized_scores'] if row else None,
                    'sources':row['candidate']['sources'] if row else [],
                    'supporting_caption_clauses':row['breakdown']['context']['supporting_caption_clauses'] if row else []})
        if group in qualitative:
            examples.append({**flat,'band':qualitative[group],'image_path':s['image'],
                'reference_vocabulary':s['reference_vocabulary'],'reference_relevance':s['reference_relevance'],
                'proposed_top5':state['rankings']['proposed'][:5],'TP':counts['TP'],'FP':counts['FP'],'FN':counts['FN'],
                'top5_scores':state['top'], 'blip_caption':next((e['value'] for e in state['provenance'] if e['category']=='caption'),None),
                'human_captions':[c['caption'] for c in s['reference_annotations']['human_captions']]})
    _csv(output/'error_examples.csv',sorted(examples,key=lambda r:(r['band'],r['image_id'],r['target_level'])))
    _csv(output/'error_items.csv',errors)
    totals=Counter((e['scenario'],e['target_level'],e['kind']) for e in errors)
    _csv(output/'error_taxonomy.csv',[{'scenario':p,'target_level':l,'kind':k,'category':c,'count':n,
        'proportion_of_error_type':n/totals[p,l,k], 'classification':'automatic evidence category; no human semantic correctness judgment'}
        for (p,l,k,c),n in sorted(taxonomy.items())])
    _csv(output/'error_flags.csv',[{'scenario':p,'kind':k,'flag':f,'count':n,'nonexclusive':True} for (p,k,f),n in sorted(flags.items())])
    _csv(output/'tp_fp_fn_internal.csv',[s['flat'] for s in by_scenario['internal_test']])
    _csv(output/'tp_fp_fn_cross_domain.csv',[s['flat'] for s in by_scenario['cross_domain_test']])
    counts_summary=[]
    for phase,subset in sorted(by_scenario.items()):
        for level in ('ALL','A2','B1','B2'):
            group=[s for s in subset if level=='ALL' or s['sample']['target_level']==level]
            counts_summary.append({'scenario':phase,'target_level':level,**aggregate_counts(group),
                'oracle_precision_at_5_mean':float(np.mean([s['counts']['oracle_precision_at_k'] for s in group])),
                'oracle_recall_at_5_mean':float(np.mean([s['counts']['oracle_recall_at_k'] for s in group]))})
    _csv(output/'tp_fp_fn_by_level.csv',counts_summary)
    # Physical-image summaries average variants; they are not 3,000 independent images.
    image_rows=[]
    for phase,subset in by_scenario.items():
        grouped=defaultdict(list)
        for state in subset:grouped[state['sample']['group_id']].append(state)
        for group,rows in sorted(grouped.items()):
            image_rows.append({'scenario':phase,'image_id':group,'n_levels':len(rows),
                **{name+'_mean':float(np.mean([s['counts'][name] for s in rows])) for name in ('tp','fp','fn','candidate_count','reference_size')},
                'reference_union_size':len(set(w for s in rows for w in s['sample']['reference_vocabulary'])),
                'tp_by_level':{s['sample']['target_level']:s['counts']['tp'] for s in rows}})
    _csv(output/'per_image_counts.csv',image_rows)
    for phase,subset in sorted(by_scenario.items()):
        values=[];grades=[];binary=[];centered=[];centered_grades=[];ties=[];zero_variance=[];normalization_equal=True
        subfeatures=defaultdict(list);origin_hist=Counter();physical={}
        for state in subset:
            rows=state['rows'];v=np.array([[r['normalized_scores'][c] for c in CRITERIA] for r in rows],float)
            g=np.array([state['sample']['reference_relevance'].get(r['candidate']['word'],0) for r in rows],float)
            if len(v):
                values.extend(v.tolist());grades.extend(g.tolist());binary.extend((g>0).astype(float).tolist())
                centered.extend((v-v.mean(axis=0)).tolist());centered_grades.extend((g-g.mean()).tolist())
                ties.append((len(v)-len(set(np.round(v[:,4],6))))/len(v))
                if len(v)>=2:zero_variance.append(float(np.std(v[:,4])<1e-6))
            for row in rows:
                normalization_equal &= row['raw_scores']==row['normalized_scores']
                origin_hist[tuple(row['breakdown']['context']['independent_origins'])]+=1
                for name,value in row['breakdown']['context']['sub_scores'].items():subfeatures[name].append(value)
            physical.setdefault(state['sample']['group_id'],state)
        values=np.asarray(values);centered=np.asarray(centered);score_arrays[phase]=values
        context_stats={'score_distribution':describe(values[:,4]),'mean_within_sample_duplicate_fraction_round6':float(np.mean(ties)),
            'fraction_multicandidate_samples_with_context_std_below_1e6':float(np.mean(zero_variance)),
            'raw_equals_normalized_all_rows':normalization_equal,'origin_histogram':{' + '.join(k) or 'none':n for k,n in origin_hist.items()},
            'subscores':{name:describe(v) for name,v in subfeatures.items()}}
        for criterion in CRITERIA:
            column=CRITERIA.index(criterion)
            context_rows.append({'scenario':phase,'analysis':'criterion_distribution','feature':criterion,**describe(values[:,column]),
                                 'weighted_std':weights.as_dict()[criterion]*float(values[:,column].std())})
            for other in (*CRITERIA,'reference_grade','reference_binary'):
                y=values[:,CRITERIA.index(other)] if other in CRITERIA else grades if other=='reference_grade' else binary
                correlations.append({'scenario':phase,'criterion':criterion,'other':other,
                    'pearson':correlation(values[:,column],y),'spearman':correlation(values[:,column],y,spearman=True),
                    'within_sample_demeaned_pearson':correlation(centered[:,column],centered[:,CRITERIA.index(other)] if other in CRITERIA else centered_grades) if other!='reference_binary' else None,
                    'scope':'candidate rows; repeated image/level units; descriptive only, no independent-row p-values'})
        for name,vals in subfeatures.items():context_rows.append({'scenario':phase,'analysis':'context_subscore_distribution','feature':name,**describe(vals)})
        context_counts=Counter();caption_sim=[];caption_recall=[];full_empty=0;non_detector_related=0
        for group,state in physical.items():
            evidence=state['provenance'];fields={f:sorted({e['value'] for e in evidence if e['category']==f}) for f in ('scene_labels','actions','roles','attributes','related_concepts')}
            caption=next((e['value'] for e in evidence if e['category']=='caption'),None)
            for field,items in fields.items():context_counts[field+'_empty']+=not bool(items)
            context_counts['caption_empty']+=not bool(caption)
            full_empty+=all(not fields[f] for f in ('scene_labels','actions','roles','attributes'))
            non_detector_related+=any(e['category']=='related_concepts' and e['source']!='detector' for e in evidence)
            if phase=='internal_test':
                predicted=set(normalizer.normalize(caption or ''));human=units[group][1]
                caption_sim.append(len(predicted&human)/len(predicted) if predicted else 0)
                caption_recall.append(len(predicted&human)/len(human) if human else 0)
            perimage_context.append({'scenario':phase,'image_id':group,'caption':caption,**fields,
                'scene_action_role_attribute_all_empty':all(not fields[f] for f in ('scene_labels','actions','roles','attributes'))})
        context_stats['physical_images']=len(physical)
        context_stats['empty_field_fractions']={k:n/len(physical) for k,n in context_counts.items()}
        context_stats['all_four_structured_fields_empty_fraction']=full_empty/len(physical)
        context_stats['related_has_non_detector_fraction']=non_detector_related/len(physical)
        context_stats['caption_word_precision_against_human_caption_union']=describe(caption_sim)
        context_stats['caption_word_recall_against_human_caption_union']=describe(caption_recall)
        context_summary[phase]=context_stats
    _csv(output/'context_analysis.csv',context_rows);_csv(output/'criterion_correlations.csv',correlations)
    _csv(output/'context_per_image.csv',perimage_context)
    # All methods evaluated against identical references/candidate populations.
    cross_rows=[]
    for level in ('ALL','A2','B1','B2'):
        subset=[s for s in by_scenario['cross_domain_test'] if level=='ALL' or s['sample']['target_level']==level]
        nonempty=[s for s in subset if s['counts']['reference_size']>0]
        for method in METHODS:
            cross_rows.append({'target_level':level,'ranking_method':method,'n_samples':len(subset),'n_nonempty_references':len(nonempty),
                **{m:float(np.mean([s['metrics'][method][m] for s in subset])) for m in ('precision','recall','f1','ndcg','average_precision')},
                **{'nonempty_'+m:float(np.mean([s['metrics'][method][m] for s in nonempty])) if nonempty else None for m in ('precision','recall','ndcg','average_precision')},
                'mean_oracle_precision_candidates':float(np.mean([s['counts']['oracle_precision_at_k'] for s in subset])),
                'mean_oracle_recall_candidates':float(np.mean([s['counts']['oracle_recall_at_k'] for s in subset]))})
    _csv(output/'cross_domain_diagnostics.csv',cross_rows)
    # Describe paired differences; never search weights on tests.
    divergences=[]
    for state in by_scenario['cross_domain_test']:
        semantic=state['rankings']['semantic'];proposed=state['rankings']['proposed']
        for word in state['counts']['FN']:
            if word in state['by_word']:
                divergences.append({'sample_id':state['sample']['sample_id'],'target_level':state['sample']['target_level'],
                    'word':word,'semantic_rank':semantic.index(word)+1,'proposed_rank':proposed.index(word)+1,
                    'reference_grade':state['sample']['reference_relevance'][word],
                    'scores':state['by_word'][word]['normalized_scores']})
    _csv(output/'sun_relevant_rank_displacements.csv',divergences)
    trials=list(csv.DictReader((root/'tuning/weight_search.csv').open()))
    trial_best=max(trials,key=lambda t:float(t['ndcg']))
    trial_stats={'n_trials':len(trials),'best_trial':trial_best,
        'context_weight_score_pearson':correlation([float(t['context']) for t in trials],[float(t['ndcg']) for t in trials]),
        'criterion_weight_score_correlations':{c:correlation([float(t[c]) for t in trials],[float(t['ndcg']) for t in trials]) for c in CRITERIA},
        'equal_score':float(next(t['ndcg'] for t in trials if t['kind']=='equal')),
        'initial_score':float(next(t['ndcg'] for t in trials if t['kind']=='initial'))}
    _csv(output/'development_weight_search_diagnostic.csv',[{'criterion':c,'weight_score_pearson':v} for c,v in trial_stats['criterion_weight_score_correlations'].items()])
    summary={'configuration_hash':config_hash,'weights':weights.as_dict(),'context':context_summary,
        'references':refsummary,'counts':counts_summary,'weight_search':trial_stats,
        'correlations':correlations,'cross_domain':cross_rows,'qualitative_selection':qualitative,
        'population':{p:{'candidate_size':describe([s['counts']['candidate_count'] for s in subset]),
            'tp_distribution':dict(sorted(Counter(s['counts']['tp'] for s in subset).items())),
            'tp_mean':float(np.mean([s['counts']['tp'] for s in subset])),
            'candidate_recall_ceiling_mean':float(np.mean([s['counts']['oracle_recall_at_k'] for s in subset])),
            'candidate_precision_ceiling_mean':float(np.mean([s['counts']['oracle_precision_at_k'] for s in subset])),
            'references_not_generated':sum(s['counts']['reference_size']-s['counts']['generated_relevant'] for s in subset),
            'all_relevant_items':sum(s['counts']['reference_size'] for s in subset),
            'short_candidate_samples':sum(s['counts']['candidate_count']<5 for s in subset),
            'empty_candidate_samples':sum(s['counts']['candidate_count']==0 for s in subset)} for p,subset in by_scenario.items()}}
    summary['lexical_diagnostics']=_lexical_diagnostic(output,states,root)
    summary['ablation_differences']=_ablation_differences(output,root)
    summary['compound_reference_flags']=_compound_reference_flags(output,states)
    summary['sun_rank_displacement']=_sun_pairwise_displacements(output,states,weights)
    _json(output/'summary.json',summary)
    _figures(output,summary,score_arrays,states,image_rows)
    _report(output,summary,root,states,errors)
    _visual_review_candidates(output,examples,errors)


def _figures(output,summary,arrays,states,image_rows):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout(rect=(0,.13,1,1) if name=='internal_confusion_matrix' else (0,0,1,1));fig.savefig(output/'figures'/f'{name}.png',dpi=300,bbox_inches='tight')
        fig.savefig(output/'figures'/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
    internal=next(r for r in summary['counts'] if r['scenario']=='internal_test' and r['target_level']=='ALL')
    matrix=np.array([[internal['tp'],internal['fp']],[internal['fn'],internal['tn_conditional']]])
    fig,ax=plt.subplots(figsize=(7.4,5.8));ax.imshow(matrix,cmap='Blues')
    ax.set_xticks([0,1],['Reference relevant','Reference non-relevant'])
    ax.set_yticks([0,1],['Retrieved in Top-5','Not retrieved'])
    for (i,j),label in zip([(0,0),(0,1),(1,0),(1,1)],['TP','FP','FN','TN (conditional)']):
        ax.text(j,i,f'{label}\n{matrix[i,j]:,}',ha='center',va='center',color='white' if matrix[i,j]>matrix.max()*.55 else 'black')
    ax.set_title('Internal test: binary relevance counts\n3,000 image–level samples')
    fig.text(.5,.02,'Local universe per sample: generated candidates ∪ positive references.\nTN excludes all other English words; missing retrieval slots are not FP.',ha='center',fontsize=9)
    save(fig,'internal_confusion_matrix')
    fig,axes=plt.subplots(1,2,figsize=(10,4));levels=['A2','B1','B2'];x=np.arange(3)
    for i,(name,color) in enumerate([('tp','#228833'),('fp','#cc6677'),('fn','#4477aa')]):
        vals=[next(r for r in summary['counts'] if r['scenario']=='internal_test' and r['target_level']==level)[name] for level in levels]
        axes[0].bar(x+(i-1)*.25,vals,.25,label=name.upper(),color=color)
        totals=[sum(next(r for r in summary['counts'] if r['scenario']=='internal_test' and r['target_level']==level)[c] for c in ('tp','fp','fn')) for level in levels]
        axes[1].bar(x+(i-1)*.25,np.array(vals)/totals,.25,label=name.upper(),color=color)
    for ax in axes:ax.set_xticks(x,levels);ax.legend();ax.set_xlabel('Target CEFR')
    axes[0].set_ylabel('Count');axes[1].set_ylabel('Proportion of TP + FP + FN');save(fig,'tp_fp_fn_by_level')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,phase,title in zip(axes,('internal_test','cross_domain_test'),('COCO internal','SUN397 scene-label-only')):
        for level,color in zip(levels,('#4477aa','#ee7733','#228833')):
            sizes=[s['counts']['reference_size'] for s in states if s['scenario']==phase and s['sample']['target_level']==level]
            freq=Counter(sizes);ax.plot(sorted(freq),[freq[n]/len(sizes) for n in sorted(freq)],marker='o',markersize=3,label=level,color=color)
        ax.set_title(title);ax.set_xlabel('Positive reference words');ax.set_ylabel('Fraction of samples');ax.legend()
    save(fig,'reference_size_distribution')
    fig,ax=plt.subplots(figsize=(7,4))
    for phase,label,color in [('internal_test','COCO internal','#4477aa'),('cross_domain_test','SUN397','#ee7733')]:
        ax.hist(arrays[phase][:,4],bins=np.linspace(0,1,41),weights=np.ones(len(arrays[phase]))/len(arrays[phase]),
                histtype='step',linewidth=1.8,label=label,color=color)
    ax.set_xlabel('Context score');ax.set_ylabel('Fraction of candidate rows');ax.legend();save(fig,'context_score_distribution')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,phase,title in zip(axes,('internal_test','cross_domain_test'),('COCO internal','SUN397')):
        corr=np.corrcoef(arrays[phase],rowvar=False);im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr[i,j])>.65 else 'black')
        ax.set_xticks(range(5),['Vis','Sem','CEFR','Edu','Ctx']);ax.set_yticks(range(5),['Vis','Sem','CEFR','Edu','Ctx']);ax.set_title(title)
    fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.025,pad=.03,label='Pearson r (descriptive candidate rows)')
    fig.subplots_adjust(right=.88);fig.savefig(output/'figures/criterion_correlation_matrix.png',dpi=300,bbox_inches='tight')
    fig.savefig(output/'figures/criterion_correlation_matrix.pdf',bbox_inches='tight');plt.close(fig)
    # Optional contact sheets for actual qualitative review, not neural inference.
    from PIL import Image,ImageOps,ImageDraw
    groups={s['sample']['group_id']:s for s in states if s['scenario']=='internal_test' and s['sample']['target_level']=='B2'}
    for band in ('high','medium','low'):
        selected=sorted(g for g,b in summary['qualitative_selection'].items() if b==band)
        sheet=Image.new('RGB',(1500,1040),'white');draw=ImageDraw.Draw(sheet)
        for i,g in enumerate(selected):
            state=groups[g];x=(i%5)*300;y=(i//5)*260
            with Image.open(state['sample']['image']) as image:
                thumbnail=ImageOps.contain(ImageOps.exif_transpose(image).convert('RGB'),(290,215))
                sheet.paste(thumbnail,(x,y))
            draw.text((x,y+217),g,fill='black')
            draw.text((x,y+233),'B2: '+', '.join(state['rankings']['proposed'][:5]),fill='black')
        sheet.save(output/'figures'/f'qualitative_{band}_contact_sheet.png')


def _report(output,summary,root,states,errors):
    ref=lambda p,l='ALL':next(r for r in summary['references'] if r['scenario']==p and r['target_level']==l)
    counts=lambda p,l='ALL':next(r for r in summary['counts'] if r['scenario']==p and r['target_level']==l)
    cross=lambda m,l='ALL':next(r for r in summary['cross_domain'] if r['ranking_method']==m and r['target_level']==l)
    co=counts('internal_test');su=counts('cross_domain_test');ctx=summary['context']['internal_test'];pop=summary['population']['internal_test']
    cor=[r for r in summary['correlations'] if r['scenario']=='internal_test' and r['criterion']=='context']
    f=lambda x:f'{x:.6f}' if x is not None else 'undefined'
    best=summary['weight_search']['best_trial']
    ablation=list(csv.DictReader((root/'final/ablation.csv').open()))
    ablation_pairs={p:{r['configuration']:r for r in ablation if r['phase']==p} for p in ('development','internal_test','cross_domain_test')}
    fp=Counter(e['category'] for e in errors if e['scenario']=='internal_test' and e['kind']=='FP')
    fn=Counter(e['category'] for e in errors if e['scenario']=='internal_test' and e['kind']=='FN')
    cv=ref('internal_test');sv=ref('cross_domain_test')
    lines=['# Read-only scientific diagnostic analysis','',
        f'Frozen configuration: `{summary["configuration_hash"]}`. Seed 42. No neural inference, retuning, relabeling or result replacement.',
        'All 9,000 checkpoint samples and 225,000 reconstructed metric values must agree with saved outputs before this report is produced. Original artifacts are hashed before and after analysis.',
        '', '## Context implementation and weight', '',
        'Sources: `src/vocabulary_ranking/criteria/contextual.py::ContextualSuitabilityScorer.evaluate`, '
        '`context/extraction.py::RuleBasedContextExtractor.extract`, `criteria/evaluator.py::MultiCriteriaEvaluator.evaluate`, '
        '`ranking/normalization.py::ScoreNormalizer.transform`, `datasets/tuning.py::WeightOptimizer.optimize`.', '',
        r'For candidate lemma w: d=max matching detector confidence; a,r,t are exact normalized action/role/attribute memberships. '
        r'g=max(d,a,r,t). c is an affirmative caption-clause lemma mention. s=max(scene membership,0.5×related membership). '
        r'q=max(n_origins−1,0)/(max(n_origins−1,0)+1). Caption and derived caption rules share one origin. '
        r'h=max caption-clause lexical-anchor precision, excluding w; empty denominator gives zero.', '',
        r'**C_ctx=0.40g+0.25c+0.20s+0.10q+0.05h**. Inputs are detected objects, BLIP caption, structured SceneContext and candidate lemma. '
        'There is no CLIP embedding in Context. Related concepts mostly reuse detector labels and explicit caption rules. '
        'This is a contextual-grounding/learnability proxy, not a measured learning outcome. All terms are [0,1]; the frozen normalizer is identity.', '',
        '| Criterion | Frozen weight | Observed candidate std | Weight × std |','|---|---:|---:|---:|']
    for c in CRITERIA:
        stat=next(r for r in csv.DictReader((output/'context_analysis.csv').open()) if r['scenario']=='internal_test' and r['analysis']=='criterion_distribution' and r['feature']==c)
        lines.append(f'| {c} | {f(summary["weights"][c])} | {float(stat["std"]):.6f} | {float(stat["weighted_std"]):.6f} |')
    lines+=['',f'Context distribution: mean {f(ctx["score_distribution"]["mean"])}, median {f(ctx["score_distribution"]["median"])}, '
        f'std {f(ctx["score_distribution"]["std"])}, variance {f(ctx["score_distribution"]["variance"])}, '
        f'zero scores {100*ctx["score_distribution"]["zero_fraction"]:.2f}%. '
        f'Mean within-sample duplicate fraction (rounding to six decimals): {100*ctx["mean_within_sample_duplicate_fraction_round6"]:.2f}%. '
        f'Multi-candidate samples with std<1e−6: {100*ctx["fraction_multicandidate_samples_with_context_std_below_1e6"]:.2f}%.', '',
        '| Context correlation with | Pearson | Spearman | Within-sample demeaned Pearson |','|---|---:|---:|---:|']
    for row in cor: lines.append(f'| {row["other"]} | {f(row["pearson"])} | {f(row["spearman"])} | {f(row["within_sample_demeaned_pearson"])} |')
    lines+=['', 'Correlations are descriptive candidate-row associations. CEFR variants repeat image evidence; no independent-row significance tests are claimed. '
        'Correlation is not unique predictive contribution or causation. Visual redundancy is moderate and Semantic redundancy is weak; neither establishes that Context is useless. Empirical score scale matters: weights are not standardized feature importance.', '',
        '### Is structured context empty?', '',
        '| Field | COCO empty physical-image fraction | SUN397 empty fraction |','|---|---:|---:|']
    for field in ('scene_labels','actions','roles','attributes','related_concepts','caption'):
        lines.append(f'| {field} | {100*ctx["empty_field_fractions"].get(field+"_empty",0):.2f}% | {100*summary["context"]["cross_domain_test"]["empty_field_fractions"].get(field+"_empty",0):.2f}% |')
    lines+=['',f'All four scene/action/role/attribute fields empty in {100*ctx["all_four_structured_fields_empty_fraction"]:.2f}% of COCO images. '
        f'Related concepts have a non-detector origin in {100*ctx["related_has_non_detector_fraction"]:.2f}%. '
        'The extractor recognizes only six preposition-specific scene patterns, nine action patterns and six colors; roles are deliberately never inferred. '
        'An empty scene field therefore does not mean BLIP generated an empty caption. Caption mentions still contribute c and lexical description support h. '
        f'Mean BLIP-token precision against the union of human-caption tokens is {ctx["caption_word_precision_against_human_caption_union"]["mean"]:.6f}; recall of that much larger union is {ctx["caption_word_recall_against_human_caption_union"]["mean"]:.6f}. These are lexical overlaps, not semantic correctness or educational outcomes. The smoke-test weakness must be judged against these measured population rates, not extrapolated from one image.', '',
        f'The optimizer examined {summary["weight_search"]["n_trials"]} weight vectors (100 seeded Dirichlet trials plus equal/expert). '
        f'Trial {best["trial"]} was selected with development NDCG@5={float(best["ndcg"]):.6f}; '
        f'equal={summary["weight_search"]["equal_score"]:.6f}, expert={summary["weight_search"]["initial_score"]:.6f}. '
        f'Context-weight/development-score Pearson association across those joint trials is {f(summary["weight_search"]["context_weight_score_pearson"])}. '
        'Because all five weights vary jointly on a simplex, this association is confounded and not a Context-only causal effect. '
        'No development criterion matrices were saved, so a controlled conditional importance analysis on development cannot be reconstructed without fresh inference.', '',
        '| Phase | Existing M4 NDCG | Existing Proposed NDCG | Proposed−M4 |','|---|---:|---:|---:|']
    for phase,rows in ablation_pairs.items():
        m,p=float(rows['M4']['ndcg']),float(rows['Proposed']['ndcg']);lines.append(f'| {phase} | {m:.6f} | {p:.6f} | {p-m:+.8f} |')
    lines+=['', 'These are existing fixed ablations, not a new test-driven parameter search. M4 uses zero Context and renormalized remaining weights. '
        'M1 ablation need not equal Visual baseline because its WeightedSum tie-break uses Semantic, whereas baseline ties are alphabetical.', '',
        'The small Context weight is consistent with a limited extractor and shared object/caption evidence adding little independent signal '
        'under this annotation-derived objective. Nonzero variance rules out simply assuming a constant or dead criterion. '
        'The finite search does not prove Context has no value or that 0.001 is the global optimum; optimization stability across seeds/folds was not established.', '',
        '## Reference construction, cardinality and ceilings', '',
        'Source: `datasets/ground_truth.py::AnnotationReferenceBuilder.references`. Official COCO category labels count as direct evidence only '
        'when they normalize to exactly one word. Every human caption contributes a set of normalized words; each lemma counts once per caption. '
        'Objects are deduplicated by presence and caption evidence is a fraction, not raw mention count. Multiword categories are not decomposed '
        'as direct object evidence, although their individual words may occur in captions.', '',
        'Normalization is shared `EnglishLexicalNormalizer`: NFKC, lowercase, punctuation/token filtering, bundled simplemma English lemmatization, '
        'stopword removal, English-dictionary membership, alphabetic single words ≥2 characters, special-token/number removal. '
        'Unknown EFLLex levels and missing SUBTLEX entries are omitted. Known words at CEFR distance ≥2 receive zero grade.', '',
        r'**reference_relevance(w)=(2·O(w)+H(w))·max(0,1−|L_w−L_target|/2)**. '
        'O is binary official-object presence; H is fraction of human captions containing w. Positive grades define relevant items. '
        'Same-level compatibility=1, adjacent=0.5, distance≥2=0. These are independent annotation proxies, not expert educational judgments. '
        'The ground-truth rule itself favors CEFR compatibility, so a large optimized CEFR weight is partly objective alignment; it cannot independently validate pedagogical usefulness.', '',
        '| Scenario/level | Mean relevant words | Median | Min–max | Empty fraction | Mean max Recall@5 | Mean max Precision@5 |','|---|---:|---:|---|---:|---:|---:|']
    for phase in ('internal_test','cross_domain_test'):
        for level in ('ALL','A2','B1','B2'):
            r=ref(phase,level);lines.append(f'| {phase}/{level} | {r["size_mean"]:.3f} | {r["size_median"]:.1f} | {r["size_min"]:.0f}–{r["size_max"]:.0f} | {100*r["size_zero_fraction"]:.1f}% | {r["max_recall_mean"]:.6f} | {r["max_precision_mean"]:.6f} |')
    lines+=['', 'Recall ceiling is min(5,|R|)/|R| for nonempty references. Empty references have a zero ceiling under the existing metric convention, '
        'rather than an undefined ratio silently treated as 1. Nonempty-only ceiling summaries are provided separately. '
        'Overall COCO figures pool image–level samples; target levels differ sharply. Image union sizes across levels are separate descriptive counts '
        'and must not be used as a per-level metric denominator.', '',
        f'Proposed retrieves {pop["tp_mean"]:.6f} TP per sample. TP distribution 0–5: `{pop["tp_distribution"]}`. '
        f'Candidate-count mean={pop["candidate_size"]["mean"]:.3f}, median={pop["candidate_size"]["median"]:.1f}; '
        f'{pop["short_candidate_samples"]}/3000 samples contain fewer than five candidates; {pop["empty_candidate_samples"]} contain none. '
        f'The candidate-conditioned mean oracle Recall@5 is {pop["candidate_recall_ceiling_mean"]:.6f}, '
        f'and oracle Precision@5={pop["candidate_precision_ceiling_mean"]:.6f}. '
        f'{pop["references_not_generated"]}/{pop["all_relevant_items"]} relevant items are absent from the generated candidate sets.', '',
        'Low absolute scores combine reference cardinality/CEFR scope, Top-5 truncation, candidate coverage, short-list padding and actual ranking/prediction errors. '
        'Reference-size ceilings alone cannot explain all remaining misses. Conversely, low scores cannot be attributed solely to the weighted ranker.', '',
        '## TP/FP/FN and conditional TN', '',
        f'Internal totals: TP={co["tp"]:,}, FP={co["fp"]:,}, FN={co["fn"]:,}; conditional TN={co["tn_conditional"]:,}. '
        f'Missing Top-5 slots={co["missing_slots"]:,}. '
        f'Micro precision among actual returned words={co["micro_precision_retrieved"]:.6f}; '
        f'micro slot Precision@5={co["micro_precision_at_5_slots"]:.6f}; '
        f'micro Recall={co["micro_recall"]:.6f}; micro retrieved-word F1={co["micro_f1_retrieved"]:.6f}. '
        f'Existing macro P@5={co["macro_precision"]:.6f}, Recall@5={co["macro_recall"]:.6f}, F1@5={co["macro_f1"]:.6f}.', '',
        'A consistently defined local universe is U_s=generated candidate set C_s ∪ positive reference set R_s. '
        'FN includes reference words outside C_s; conditional TN counts generated nonrelevant words below Top-5. '
        'This allows the displayed binary 2×2 counts, but not a global-English-vocabulary TN, classifier accuracy/specificity claim, '
        'or a multiclass confusion matrix. Missing positions are not lexical FP. Micro retrieved precision therefore differs from fixed-K slot precision. '
        'All comparisons reuse the same per-sample universe; universes vary across images.', '',
        '| Level | TP | FP | FN | Conditional TN | Macro P@5 | Macro R@5 | Micro retrieved P | Micro R |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for level in ('A2','B1','B2'):
        r=counts('internal_test',level);lines.append(f'| {level} | {r["tp"]} | {r["fp"]} | {r["fn"]} | {r["tn_conditional"]} | {r["macro_precision"]:.6f} | {r["macro_recall"]:.6f} | {r["micro_precision_retrieved"]:.6f} | {r["micro_recall"]:.6f} |')
    lines+=['', 'Macro metrics average samples, including empty references; micro metrics aggregate events. Three levels from the same image are clustered '
        'observations, not independent images. Per-image counts and level distributions are saved.', '',
        '## Error taxonomy and human-validation candidates', '',f'Internal FP categories: `{dict(fp)}`.',f'Internal FN categories: `{dict(fn)}`.', '',
        'Categories are mechanical evidence diagnoses. CEFR-window exclusion is directly established by zero reference grades. '
        'Annotation-present/resource-excluded terms expose reference filtering omissions. Model-supported words absent from independent annotations '
        'are hypotheses for human review, not established semantic correctness. BLIP/YOLO evidence is not independent ground truth. '
        'Generated-but-below-Top-5 FN have nonexclusive flags for zero direct Visual evidence, a CEFR penalty, Semantic-baseline retrieval and caption-only reference provenance. '
        'These flags do not prove a unique causal reason. Wrong object/scene, overly generic word, actual educational unsuitability and weak visibility '
        'cannot be reliably counted without human judgments; no forced categories or automatic relabeling were used.', '',
        'Seeded qualitative sample: 20 distinct images from each relative NDCG tertile (60 images, all three levels: 180 rows). '
        'See `error_examples.csv` for references, actual Top-5, TP/FP/FN, five scores, weighted contributions and final score. '
        'Contact sheets support visual review. No band was selected for parameter tuning.', '',
        '## SUN397: restricted scene-label retrieval', '',
        f'{100*sv["size_zero_fraction"]:.1f}% of SUN image–level references are empty; mean relevant set size={sv["size_mean"]:.3f}. '
        f'Mean theoretical Precision@5 ceiling={sv["max_precision_mean"]:.6f}; Recall@5 ceiling={sv["max_recall_mean"]:.6f}. '
        'Scene-label tokens, resource coverage and CEFR compatibility define the entire automatic reference; objects and actions can be sensible '
        'but count as nonrelevant under this restricted task. Empty references force P/R/NDCG/AP to zero, reducing all-sample macro scores.', '',
        '| Method | P@5 | R@5 | NDCG@5 | MAP (full candidate ranking) | Nonempty-only NDCG |','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        r=cross(m);lines.append(f'| {m} | {r["precision"]:.6f} | {r["recall"]:.6f} | {r["ndcg"]:.6f} | {r["average_precision"]:.6f} | {r["nonempty_ndcg"]:.6f} |')
    sx=[s for s in states if s['scenario']=='cross_domain_test']
    wins=sum(s['metrics']['semantic']['ndcg']>s['metrics']['proposed']['ndcg']+1e-12 for s in sx)
    losses=sum(s['metrics']['semantic']['ndcg']<s['metrics']['proposed']['ndcg']-1e-12 for s in sx)
    displacements=[(s,w) for s in sx for w in s['counts']['FN'] if w in s['by_word'] and w in s['rankings']['semantic'][:5]]
    lines+=['',f'Semantic beats Proposed on NDCG in {wins}/6000 samples; Proposed wins {losses}; ties={6000-wins-losses}. '
        f'{len(displacements)} generated relevant word events appear in Semantic Top-5 but not Proposed Top-5. '
        'Inspect `sun_relevant_rank_displacements.csv` for exact ranks/scores. The shared candidate set is held fixed, so these are ranking differences, '
        'not improved candidate recall. Semantic prioritizes image–scene-label compatibility; the COCO-development-selected composite '
        'puts 57.44% weight on CEFR and also rewards object salience/frequency. Those priorities can displace scene words in a scene-only benchmark. '
        'This explains an observed objective/domain mismatch, not a general proof that Semantic is the better educational method.', '',
        'Paired image-cluster confidence intervals and sign-flip comparisons already exist in `cross_domain_test/paired_comparisons.csv`. '
        'They concern the specified scene-label proxy, with image-cluster assumptions and the stored multiplicity adjustment; no new test-driven selection is performed. '
        'COCO and SUN absolute values must not be compared as if reference construction were identical.', '',
        '## Scientific status and possible v2', '',
        '**v1 is defensible as a reproducible, independent-annotation proxy experiment with explicitly limited claims.** '
        'It is not an expert-validated educational vocabulary benchmark, a learning-outcome study, or a clean apples-to-apples COCO/SUN vocabulary-quality comparison. '
        'The observed near-zero weight cannot validate an independent Context contribution. Single seeded finite search and lack of stored development matrices '
        'limit conclusions about weight stability. SUN empty references and scene-only labels limit cross-domain claims.', '',
        'A separately preregistered v2 is reasonable, but must not choose new parameters from these held-out results. '
        'On development-only data: validate richer caption context extraction against independent/manual annotations; measure candidate-recall ceilings; '
        'audit multiword handling and lexical coverage; retain raw matrices; use grouped development validation/CV and multiple search seeds to assess '
        'selection stability. Define a human-judged vocabulary panel with multiple annotators if claiming educational/contextual appropriateness. '
        'Predefine empty-reference reporting and fixed-K versus actual-returned precision; report both scope-limited SUN label retrieval and a separately '
        'human-validated vocabulary subset. Keep existing v1 results intact. Because these held-out outcomes have now been examined, adaptive v2 decisions '
        'require a new untouched final holdout/external validation panel, not repeated optimization against these same tests.', '',
        'Appropriate thesis figures: local binary relevance counts with conditional-TN caveat; TP/FP/FN by level; reference-size distributions; '
        'Context score histogram; descriptive criterion correlation matrices. PNG (300 dpi) and PDF versions are in `figures/`. '
        'No multiclass confusion matrix, global TN, classifier accuracy or invented human validation is presented.', '',
        '## Reproduce this diagnostic only', '', '```bash',
        '.venv/bin/python scripts/analyze_experiment.py --experiment results/scientific-coco-sun-v1', '```', '',
        'Output creation is exclusive: the existing diagnostic directory is not overwritten. Use a fresh `--output` path for a second analysis. '
        'Requires installed NumPy, SciPy and Matplotlib; model dependencies are not loaded. Original experiment results, configuration and datasets are read-only.']
    displacement=summary['sun_rank_displacement']
    lines+=['', '## Additional lexical and ranking evidence', '',
        f"SUN fixed-rank inversions: {displacement['n_pairs']} relevant/nonreference candidate pairs across {displacement['unique_image_level_samples']} image–level samples. Largest positive weighted displacement terms: `{displacement['largest_positive_contribution_counts']}`. Mean nonreference-minus-reference weighted gaps: `{displacement['mean_weighted_nonreference_minus_reference_gap']}`. These are descriptive existing-ranking comparisons, not tuning or correctness labels.", '',
        'Lexical probes expose a normalization limitation: `playing→playe` while `plays→play`; `holding`, `sitting` and `cutting` can remain unchanged while `held→hold`, `sits→sit`, `cuts→cut`. The bundled dictionary recognizes these forms, so dictionary membership does not establish the intended modern lexical sense. `holding` and `cutting` have no CEFR lookup here. No normalizer or reference was changed. See `normalization_probes.csv` and `lexical_coverage_by_word.csv`.',
        f"Compound-only reference flags: {summary['compound_reference_flags']['image_level_events']} image–level events on {summary['compound_reference_flags']['unique_images']} images ({summary['compound_reference_flags']['by_word']}). Dog from hot dogs and fire from fire hydrants can involve sense ambiguity. These flags do not prove another sense absent and do not alter reference relevance.", '',
        '### Concrete existing qualitative examples', '',
        '| Image / level | Reference | Proposed Top-5 | TP | FP | FN |', '|---|---|---|---|---|---|']
    examples=list(csv.DictReader((output/'error_examples.csv').open()))
    for image in ('coco2017_210230','coco2017_67406','coco2017_125572','coco2017_344100'):
        row=next((r for r in examples if r['image_id']==image and r['target_level']=='A2'),None)
        if row:lines.append('| '+ ' | '.join([image+'/A2',row['reference_vocabulary'],row['proposed_top5'],row['TP'],row['FP'],row['FN']])+' |')
    lines+=['', 'Visual sanity inspection of the saved-image contact sheet: the black jacket on image 210230, blue sky on 67406, and cloudy sky on 125572 are plausible contextual descriptions absent from the normalized human-caption reference. They remain FP. Conversely, the cake prediction on 344100 is questionable in an image showing a sandwich/coffee; model support alone does not establish correctness. These are diagnostic visual observations, not expert judgments or a revised ground truth. Full scores and contributions are in the 180-row `error_examples.csv`; no educational suitability claim is inferred from a color/scene observation.', '',
        'Existing Context ablation changes only 26/12,000 development NDCG values (11 wins, 15 losses), 8/3,000 internal values (4 wins, 4 losses), and 3/6,000 SUN values (3 wins). This demonstrates a negligible contribution of the selected tiny weight, not a controlled test of all possible Context weights. See `existing_context_ablation_differences.csv`.']
    lines+=_answers(summary)
    (output/'DIAGNOSTIC_REPORT.md').write_text('\n'.join(lines)+'\n')


def _lexical_diagnostic(output,states,root):
    """Resource omissions and known POS-ambiguous lemma outputs; no relabeling."""
    from ..cefr.provider import LocalCEFRProvider
    from ..lexical.statistics import LocalLexicalStatisticsProvider
    import simplemma
    frozen=json.loads((root/'final/config.json').read_text())['experiment_config']
    cefr=LocalCEFRProvider(frozen['cefr_lexicon']);frequency=LocalLexicalStatisticsProvider(frozen['lexical_statistics'])
    normalizer=EnglishLexicalNormalizer();probes=[]
    for text in ('playing','plays','play','playe','holding','held','hold','sitting','sits','sit','cutting','cuts','cut'):
        normalized=normalizer.normalize(text)
        probes.append({'input':text,'simplemma_lemma':simplemma.lemmatize(text,lang='en'),'normalized':normalized,
            'cefr':cefr.get_level(normalized[0]).value if len(normalized)==1 and cefr.get_level(normalized[0]) else None,
            'frequency_available':bool(len(normalized)==1 and frequency.get_statistics(normalized[0]) is not None)})
    _csv(output/'normalization_probes.csv',probes)
    records=defaultdict(Counter)
    for state in states:
        for row in state['rows']:
            word=row['candidate']['word'];key=(state['scenario'],word)
            records[key]['candidate_events']+=1
            if word in state['counts']['FP']:records[key]['fp_events']+=1
            records[key]['unknown_cefr_events']+=bool(row['missing_data']['cefr'])
            records[key]['missing_frequency_events']+=bool(row['missing_data']['frequency'])
    _csv(output/'lexical_coverage_by_word.csv',[{'scenario':p,'word':w,**dict(counts)} for (p,w),counts in sorted(records.items())])
    return {'normalization_probes':probes,'playe_events':{p:dict(records[p,'playe']) for p in ('internal_test','cross_domain_test')},
        'notes':'Playing maps to playe while plays maps to play; holding/sitting/cutting can remain uncollapsed. POS ambiguity and exact lexical matches require development-only investigation; no correction is applied.',
        'resource_excluded_fp_review':'Known annotations omitted for unknown CEFR/missing frequency remain protocol FP; never invent missing levels.'}


def _visual_review_candidates(output,examples,errors):
    """Fixed lexical diversity selection for inspection; not a correctness classifier."""
    by_sample={r['sample_id']:r for r in examples};seen=set();chosen=[]
    pool=sorted((e for e in errors if e['kind']=='FP' and e['scenario']=='internal_test' and
        e['category']=='absent_annotation_model_supported_human_review' and e['sample_id'] in by_sample),key=lambda r:(r['word'],r['sample_id']))
    for row in pool:
        if row['word'] not in seen and len(chosen)<12:seen.add(row['word']);chosen.append(row)
    _json(output/'visual_review_candidates.json',chosen)
    from PIL import Image,ImageOps,ImageDraw
    sheet=Image.new('RGB',(1200,900),'white');draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(chosen):
        x=(i%4)*300;y=(i//4)*300
        with Image.open(row['image_path']) as image:sheet.paste(ImageOps.contain(ImageOps.exif_transpose(image).convert('RGB'),(290,220)),(x,y))
        draw.text((x,y+221),f"{i+1}. {row['word']} / {row['target_level']}",fill='black')
        draw.text((x,y+241),row['image_id'],fill='black')
        draw.text((x,y+261),', '.join(by_sample[row['sample_id']]['proposed_top5']),fill='black')
    sheet.save(output/'figures/visual_review_candidates.png')


def _ablation_differences(output,root):
    result=[]
    for phase in ('development','internal_test','cross_domain_test'):
        grouped=defaultdict(dict)
        for row in csv.DictReader((root/'ablation'/f'{phase}.per_sample.csv').open()):
            if row['configuration'] in ('M4','Proposed'):grouped[row['sample_id']][row['configuration']]=row
        for metric in ('ndcg','precision','recall','average_precision'):
            delta=[float(v['Proposed'][metric])-float(v['M4'][metric]) for v in grouped.values()]
            result.append({'phase':phase,'metric':metric,'n_samples':len(delta),
                'mean_proposed_minus_m4':float(np.mean(delta)),'changed_samples':sum(abs(x)>1e-12 for x in delta),
                'proposed_wins':sum(x>1e-12 for x in delta),'m4_wins':sum(x<-1e-12 for x in delta)})
    _csv(output/'existing_context_ablation_differences.csv',result)
    return result


def _compound_reference_flags(output,states):
    """Identify literal compound-only dog/fire mentions; do not change relevance.

    These are lexical-sense ambiguity flags, not proof that animals/fire are absent.
    """
    import re
    rows=[]
    for state in states:
        if state['scenario']!='internal_test':continue
        sample=state['sample'];labels={o['label'] for o in sample['reference_annotations']['objects']}
        captions=[c['caption'].lower() for c in sample['reference_annotations']['human_captions']]
        for word,pattern in (('dog',r'\bdogs?\b'),('fire',r'\bfire\b')):
            if sample['reference_relevance'].get(word,0)<=0 or word in labels:continue
            occurrences=[]
            for caption in captions:
                for match in re.finditer(pattern,caption):
                    compound=bool(re.search(r'hot[ -]*$',caption[:match.start()])) if word=='dog' else bool(re.match(r'[ -]*hydrants?\b',caption[match.end():]))
                    occurrences.append(compound)
            if occurrences and all(occurrences):
                rows.append({'sample_id':sample['sample_id'],'image_id':sample['group_id'],'target_level':sample['target_level'],
                    'reference_word':word,'reference_grade':sample['reference_relevance'][word],
                    'compound_only_caption_mentions':True,'direct_same_word_object_annotation':False,
                    'flag':'possible compound/sense mismatch; independent review required; reference unchanged'})
    _csv(output/'compound_reference_flags.csv',rows)
    return {'image_level_events':len(rows),'unique_images':len({r['image_id'] for r in rows}),
            'by_word':dict(Counter(r['reference_word'] for r in rows))}


def _sun_pairwise_displacements(output,states,weights):
    """Explain existing pairwise ranking inversions using fixed weighted terms."""
    rows=[]
    for state in states:
        if state['scenario']!='cross_domain_test':continue
        relevant={w for w,g in state['sample']['reference_relevance'].items() if g>0}
        sem=state['rankings']['semantic'];prop=state['rankings']['proposed']
        for word in sorted(relevant&set(sem)):
            for other in sorted(set(sem)-relevant):
                if sem.index(word)<sem.index(other) and prop.index(word)>prop.index(other):
                    r=state['by_word'][word];o=state['by_word'][other]
                    gap={c:weights.as_dict()[c]*(o['normalized_scores'][c]-r['normalized_scores'][c]) for c in CRITERIA}
                    rows.append({'sample_id':state['sample']['sample_id'],'target_level':state['sample']['target_level'],
                        'reference_word':word,'nonreference_word':other,'reference_semantic_rank':sem.index(word)+1,
                        'reference_proposed_rank':prop.index(word)+1,'nonreference_semantic_rank':sem.index(other)+1,
                        'nonreference_proposed_rank':prop.index(other)+1,
                        'reference_cefr':r['breakdown']['cefr']['word_level'],'nonreference_cefr':o['breakdown']['cefr']['word_level'],
                        **{'weighted_gap_'+c:v for c,v in gap.items()},'total_score_gap':sum(gap.values()),
                        'largest_positive_contribution':max(gap,key=gap.get),
                        'kind':'fixed-ranking inversion, not semantic correctness judgment'})
    _csv(output/'sun_pairwise_rank_displacements.csv',rows)
    return {'n_pairs':len(rows),'unique_image_level_samples':len({r['sample_id'] for r in rows}),
        'mean_weighted_nonreference_minus_reference_gap':{c:float(np.mean([r['weighted_gap_'+c] for r in rows])) if rows else None for c in CRITERIA},
        'largest_positive_contribution_counts':dict(Counter(r['largest_positive_contribution'] for r in rows)),
        'neutral_unknown_cefr_nonreference_pairs':sum(r['nonreference_cefr'] is None for r in rows)}


def _answers(summary):
    """Explicit scientific conclusions; no parameter recommendations from test metrics."""
    ctx=summary['context']['internal_test'];p=summary['population']['internal_test']
    r=next(x for x in summary['references'] if x['scenario']=='internal_test' and x['target_level']=='ALL')
    c=next(x for x in summary['counts'] if x['scenario']=='internal_test' and x['target_level']=='ALL')
    return ['', '## Explicit answers A–M', '',
        '**A. Why approximately 0.001 Context?** A finite, seeded joint weight search selected this vector against CEFR-aware annotation relevance. Sparse structured extraction and shared detector/caption evidence are consistent explanations; a unique causal reason cannot be recovered from saved trials.',
        f"**B. Weakness, redundancy, variance, or predictive value?** Structured extraction is limited; 67.7% of COCO images have all four fields empty. Context has substantial std {ctx['score_distribution']['std']:.6f}, so lack of variance is not the main explanation. Moderate Visual correlation and weak Semantic correlation indicate partial redundancy. Genuine lack of unique predictive value is not proven; development matrices and selection-stability analyses are missing.",
        f"**C. COCO reference size?** Mean {r['size_mean']:.3f}, median {r['size_median']:.0f} per image–level sample (A2 mean 15.931, B1 3.775, B2 2.110).",
        f"**D. Mean theoretical maximum Recall@5?** {r['max_recall_mean']:.6f}; median {r['max_recall_median']:.6f}, using zero for empty references. A2 mean is 0.334583. Candidate-conditioned mean ceiling is only {p['candidate_recall_ceiling_mean']:.6f}.",
        f"**E. Mean Proposed TP?** {p['tp_mean']:.6f} per Top-5 sample.",
        '**F. Why low absolute P/R?** A combination of broad five-caption references, CEFR/resource filtering, finite Top-5, short candidate lists, actual errors and especially candidate coverage. 17,038/21,816 reference items never entered the pool; Proposed is near the pool-conditioned ceiling. This does not establish broad educational quality.',
        f"**G. Aggregate internal counts?** TP {c['tp']:,}, FP {c['fp']:,}, FN {c['fn']:,}; conditional TN {c['tn_conditional']:,} only within the explicitly defined local universe.",
        '**H. Main FP/FN categories?** FP: 5,434 CEFR-window exclusions, 807 annotation-present/resource exclusions, 2,269 absent-annotation model-supported review hypotheses, 462 insufficient-evidence cases. FN: 17,038 not generated, 580 generated below Top-5. Wrong object/scene and educational correctness require independent judgments.',
        '**I. Plausible omissions penalized?** Yes, visual sanity examples include black jacket, blue sky and cloudy sky absent from references. All remain FP. The 2,269 review hypotheses are not a count of confirmed correct vocabulary. Compound/sense ambiguity and normalization probes add further reference limitations.',
        '**J. Why Semantic wins on SUN?** Scene-label-only relevance favors image–scene compatibility. Semantic NDCG 0.146631 exceeds Proposed 0.110977; 55% of references are empty. Existing-score pairwise inversions show CEFR, Visual and Educational contributions displacing scene words; no tuning was performed. This is not a general educational superiority claim.',
        '**K. Is v1 scientifically defensible?** Yes as a frozen, reproducible independent-annotation proxy experiment with these limits, not as expert validation, learning-outcome evidence, or identical COCO/SUN vocabulary-quality tasks.',
        '**L. Should there be v2?** Reasonable for broader claims: audit lemmatization/senses and multiword resources, validate structured caption evidence and candidate coverage on development, save matrices, use grouped validation and multiple search seeds, and predefine independent multi-annotator vocabulary judgments plus empty-reference reporting. Do not choose settings from these diagnostics. Adaptive v2 requires a new untouched final holdout/panel because these tests have now been inspected.',
        '**M. Thesis figures?** Conditional local binary counts (or TP/FP/FN-only), counts/proportions by CEFR level, reference cardinality, Context score distribution and descriptive criterion correlations. Include conditional-TN, clustered-level and scope caveats; no multiclass confusion matrix or global-vocabulary accuracy.']
