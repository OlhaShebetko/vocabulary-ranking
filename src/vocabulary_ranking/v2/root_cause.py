"""Read-only OOF diagnostic decomposition; never select/refit models or freeze.

Source counts use (sample_id, word) events. Physical events and lexical types are
also reported. Overlap is intentional; exact membership combinations provide an
exclusive partition. 'Displacement' pairs entrant/lost slots by rank, a descriptive
accounting convention, not independent causal credit for overlapping sources.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from ..datasets.schema import DataLeakageError, require_development
from ..evaluation.checkpoints import atomic_json, digest, file_hash
from ..evaluation.metrics import _scaled_gain
from ..config import RankingWeights
from .development import load_development, write_csv
from .validation import CRITERIA, METRICS, RankingTable, clustered_bootstrap


def families(sources):
    """Collapse recorded provenance tags without a word-specific dictionary."""
    out=set()
    for s in sources:
        if s=='original_v1_candidate':out.add('original_v1_candidate')
        elif s=='detector':out.add('detector')
        elif s=='lexical_expansion':out.add('lexical_expansion')
        elif s.startswith('caption_'):out.add('caption')
        elif 'context' in s:out.add('structured_context')
        else:out.add(s)
    return out


def rank_record(record, weights):
    """Preserve the executed weighted sum and Semantic/alphabetical tie rule."""
    RankingWeights(*weights)
    words=record['words'];values=record['scores']
    if len(words)!=len(values) or len(set(words))!=len(words):raise ValueError('Invalid candidate record')
    totals={}
    for word,scores in zip(words,values):
        if len(scores)!=5 or not all(math.isfinite(x) and 0<=x<=1 for x in scores):raise ValueError('Invalid criterion score')
        total=0.
        for score,weight in zip(scores,weights):total+=score*weight
        totals[word]=min(1.,max(0.,total))
    semantic=dict(zip(words,(v[1] for v in values)))
    return sorted(words,key=lambda w:(-totals[w],-semantic[w],w)),totals


def compare_sample(v1,v2,weights,reference,k=5):
    """Exact DCG accounting with a common independent-reference denominator.

    Delta = added-word contribution + removed-word contribution + shared-word
    rank contribution, divided by common IDCG. This is algebraic accounting,
    not a new counterfactual experiment. Shared words must have identical scores.
    """
    a=set(v1['words']);b=set(v2['words']);common=a&b
    x=dict(zip(v1['words'],v1['scores']));y=dict(zip(v2['words'],v2['scores']))
    if any(x[w]!=y[w] for w in common):raise ValueError('Candidate control changes common criterion scores')
    ra,sa=rank_record(v1,weights);rb,sb=rank_record(v2,weights)
    ta,tb=ra[:k],rb[:k];positive={w for w,g in reference.items() if g>0}
    gained=(set(tb)-set(ta))&positive;lost=(set(ta)-set(tb))&positive
    maxgrade=max(reference.values(),default=0)
    idcg=sum(_scaled_gain(g,maxgrade)/math.log2(i+2) for i,g in enumerate(sorted(reference.values(),reverse=True)[:k])) if maxgrade else 0
    def contributions(top):
        return {w:(_scaled_gain(reference.get(w,0),maxgrade)/math.log2(i+2)/idcg if idcg else 0.) for i,w in enumerate(top)}
    ca,cb=contributions(ta),contributions(tb)
    added=sum(cb.get(w,0) for w in b-a);removed=-sum(ca.get(w,0) for w in a-b)
    shifted=sum(cb.get(w,0)-ca.get(w,0) for w in common)
    delta=sum(cb.values())-sum(ca.values())
    assert math.isclose(delta,added+removed+shifted,abs_tol=1e-12)
    entrants=[w for w in tb if w not in ta];exits=[w for w in ta if w not in tb]
    # Pair slot turnover deterministically, including nonpositive exits/entrants.
    pairs=list(zip(entrants,exits))
    tp_displacing={entry for entry,exit in pairs if entry in b-a and exit in positive}
    return {'ranking_v1':ra,'ranking_v2':rb,'scores_v1':sa,'scores_v2':sb,'top_v1':ta,'top_v2':tb,'tp_gained':gained,'tp_lost':lost,
            'added':b-a,'removed':a-b,'delta':delta,'added_ndcg':added,'removed_ndcg':removed,'shared_rank_ndcg':shifted,
            'ndcg_v1':sum(ca.values()),'ndcg_v2':sum(cb.values()),'displacing_entries':tp_displacing,'pairs':pairs,
            'outcome':'improved' if delta>1e-12 else 'worsened' if delta< -1e-12 else 'unchanged'}


def _counter():
    return {'words':set(),'physical':set(),'events':0,'positive':0,'new_positive':0,'exclusive_positive':0,'retrieved':0,'tp':0,'fp':0,
            'score_sum':0.,'rank_sum':0.,'displacing':0,'fp_displacing':0,'entering':0,'new_events':0,'new_tp':0,'new_fp':0,'visual_sum':0.,'context_sum':0.,'evidence':0}


def analyze(samples, records, selections, saved_predictions):
    """Analyze approved references and existing OOF predictions without tuning."""
    source=defaultdict(_counter);relations=defaultdict(_counter);transitions=[];examples=[];coverage=defaultdict(list);candidate_events=[]
    totals=Counter();n=len(samples)
    for number,s in enumerate(samples):
        group=s.group_id;level=s.target_level.value;fold=saved_predictions['proposed',s.sample_id]['fold'];selection=selections[fold]
        payload=records[group];v2=payload['variants'][selection['parameter']+'|'+level];v1=payload['variants']['v1_candidates|'+level]
        weights=[selection['weights'][c] for c in CRITERIA];comparison=compare_sample(v1,v2,weights,s.reference_relevance)
        for method,top,score in [('proposed',comparison['top_v2'],comparison['ndcg_v2']),('architecture_v1_candidates',comparison['top_v1'],comparison['ndcg_v1'])]:
            saved=saved_predictions[method,s.sample_id]
            if saved['top5']!=top or not math.isclose(saved['ndcg'],score,abs_tol=1e-12):raise ValueError('OOF replay differs from completed predictions')
        ref={w for w,g in s.reference_relevance.items() if g>0};set1=set(v1['words']);set2=set(v2['words']);top2=comparison['top_v2'];rank={w:i+1 for i,w in enumerate(top2)}
        tags={w:set(ss)|({'original_v1_candidate'} if w in set1 else set()) for w,ss in zip(v2['words'],v2['sources'])}
        evidence=dict(zip(v2['words'],v2['expansion_evidence']));pos_added=comparison['added']&ref
        expansion_displaces=[w for w in comparison['displacing_entries'] if 'lexical_expansion' in tags[w]]
        pos_displaces=[w for w in comparison['displacing_entries'] if tags[w]&{'caption_noun','caption_verb','caption_adjective'} and 'lexical_expansion' not in tags[w]]
        # Shared scores/weights are exactly fixed: Context/weight changes cannot
        # explain this head-to-head. Changing the pool can still shift ranks.
        reason=('added_expansion_displaced_TP' if expansion_displaces else 'added_caption_POS_displaced_TP' if pos_displaces else 'removed_v1_TP' if comparison['tp_lost']&comparison['removed'] else 'other_grade_or_rank_change') if comparison['outcome']=='worsened' else 'not_worsened'
        row={'sample_id':s.sample_id,'group_id':group,'target_level':level,'fold':fold,'phase':'development_outer_validation','outcome':comparison['outcome'],'primary_mechanism':reason,
             'ndcg_v1':comparison['ndcg_v1'],'ndcg_v2':comparison['ndcg_v2'],'ndcg_delta':comparison['delta'],
             'added_candidate_ndcg_component':comparison['added_ndcg'],'removed_candidate_ndcg_component':comparison['removed_ndcg'],'shared_rank_ndcg_component':comparison['shared_rank_ndcg'],
             'tp_gained':len(comparison['tp_gained']),'tp_lost':len(comparison['tp_lost']),'net_tp':len(comparison['tp_gained'])-len(comparison['tp_lost']),
             'added_candidate_count':len(comparison['added']),'removed_candidate_count':len(comparison['removed']),
             'expansion_tp_displacing_entries':len(expansion_displaces),'caption_pos_tp_displacing_entries':len(pos_displaces),
             'context_score_change':False,'weight_change':False,'top5_v1':comparison['top_v1'],'top5_v2':top2,'gained_positive_words':sorted(comparison['tp_gained']),'lost_positive_words':sorted(comparison['tp_lost'])}
        transitions.append(row);totals[comparison['outcome']]+=1;totals[reason]+=1;totals['tp_gained']+=row['tp_gained'];totals['tp_lost']+=row['tp_lost'];totals['new_positive_candidates']+=len(pos_added)
        if sum(x['kind']=='transition_'+comparison['outcome'] for x in examples)<6:
            examples.append({'kind':'transition_'+comparison['outcome'],'sample_id':s.sample_id,'group_id':group,'target_level':level,'word':'','caption':payload['caption'],'top5_v1':comparison['top_v1'],'top5_v2':top2,'detail':row['primary_mechanism'],'reference_grade':'','hypothesis_only':False})
        for architecture,record,top in [('v1',v1,comparison['top_v1']),('v2',v2,top2)]:
            ws=set(record['words']);covered=len(ws&ref);ceiling=min(5,covered)/len(ref) if ref else 0.;rec=len(set(top)&ref)/len(ref) if ref else 0.
            coverage[architecture].append({'group':group,'level':level,'count':len(ws),'positive':len(ref),'covered':covered,'ceiling':ceiling,'recall':rec,'precision':len(set(top)&ref)/5})
        for word,ss,values in zip(v2['words'],v2['sources'],v2['scores']):
            membership=tags[word];positive=word in ref;retrieved=word in rank;new=word not in set1
            selections_to_count=[('overlapping',tag) for tag in sorted(membership)]
            selections_to_count.append(('exclusive_membership_combination',' + '.join(sorted(membership))))
            if len(membership)==1:selections_to_count.append(('exclusive_single_source',next(iter(membership))))
            if new:
                fs=families(ss);selections_to_count.extend(('new_overlapping_family',tag) for tag in sorted(fs))
                selections_to_count.append(('new_exclusive_family_combination',' + '.join(sorted(fs))))
            candidate_events.append({'sample_id':s.sample_id,'group_id':group,'target_level':level,'word':word,'is_original_v1':not new,'sources':sorted(membership),'reference_grade':s.reference_relevance.get(word,0),'final_score':comparison['scores_v2'][word],'rank':rank.get(word,''),'expansion_evidence':evidence[word]})
            for analysis,tag in selections_to_count:
                c=source[analysis,tag];c['words'].add(word);c['physical'].add((group,word));c['events']+=1;c['positive']+=positive;c['new_positive']+=positive and new
                c['exclusive_positive']+=positive and len(membership)==1;c['retrieved']+=retrieved;c['tp']+=positive and retrieved;c['fp']+=(not positive) and retrieved
                c['score_sum']+=comparison['scores_v2'][word];c['rank_sum']+=rank.get(word,0);c['displacing']+=word in comparison['displacing_entries'];c['fp_displacing']+=word in comparison['displacing_entries'] and not positive;c['entering']+=retrieved and new;c['new_events']+=new
                c['new_tp']+=retrieved and new and positive;c['new_fp']+=retrieved and new and not positive
            if 'lexical_expansion' in membership:
                # Relation membership overlaps when one lemma has multiple anchors.
                rels={e['relation'] for e in evidence[word]}
                if not rels:raise ValueError('Expansion lacks recorded relation provenance')
                for relation in {'ALL',*rels}:
                    c=relations[relation];c['words'].add(word);c['physical'].add((group,word));c['events']+=1;c['positive']+=positive;c['new_positive']+=positive and new;c['retrieved']+=retrieved;c['tp']+=positive and retrieved;c['fp']+=(not positive) and retrieved
                    c['score_sum']+=comparison['scores_v2'][word];c['rank_sum']+=rank.get(word,0);c['displacing']+=word in comparison['displacing_entries'];c['fp_displacing']+=word in comparison['displacing_entries'] and not positive;c['entering']+=retrieved and new;c['new_events']+=new;c['visual_sum']+=values[0];c['context_sum']+=values[4];c['evidence']+=len(evidence[word])
                    c['exclusive_positive']+=positive and len(membership)==1;c['new_tp']+=retrieved and new and positive;c['new_fp']+=retrieved and new and not positive
                if not positive and retrieved and len([x for x in examples if x['kind']=='expansion_unjudged_retrieved'])<12:
                    examples.append({'kind':'expansion_unjudged_retrieved','sample_id':s.sample_id,'group_id':group,'target_level':level,'word':word,'caption':payload['caption'],'top5_v1':comparison['top_v1'],'top5_v2':top2,'detail':evidence[word],'reference_grade':s.reference_relevance.get(word,0),'hypothesis_only':True})
    def summarize(c):
        return {'unique_word_types':len(c['words']),'unique_image_word_events':len(c['physical']),'candidate_level_events':c['events'],'top5_entries':c['retrieved'],'tp':c['tp'],'fp':c['fp'],
                'retrieved_precision':c['tp']/c['retrieved'] if c['retrieved'] else None,'reference_positive_coverage_events':c['positive'],
                'new_positive_coverage_relative_v1':c['new_positive'],'exclusive_single_source_positive_coverage_events':c['exclusive_positive'],
                'mean_final_score':c['score_sum']/c['events'] if c['events'] else None,'mean_rank_when_retrieved':c['rank_sum']/c['retrieved'] if c['retrieved'] else None,
                'new_candidate_level_events':c['new_events'],'new_top5_entries':c['entering'],'new_top5_tp':c['new_tp'],'new_top5_fp':c['new_fp'],'tp_displacing_entry_events':c['displacing'],'fp_entries_paired_with_lost_v1_tp':c['fp_displacing'],'percent_new_entries_paired_with_lost_v1_tp':100*c['displacing']/c['entering'] if c['entering'] else None}
    source_rows=[{'analysis':a,'source':tag,**summarize(c)} for (a,tag),c in sorted(source.items())]
    relation_rows=[{'relation':tag,**summarize(c),'mean_visual_score':c['visual_sum']/c['events'],'mean_context_score':c['context_sum']/c['events'],'anchor_relation_evidence_events':c['evidence'],'sense_policy':'first configured sense; not independently validated'} for tag,c in sorted(relations.items())]
    relation_rows.append({'relation':'hyponym','candidate_level_events':0,'top5_entries':0,'tp':0,'fp':0,'sense_policy':'not generated by this architecture'})
    tradeoff=[]
    for architecture,allrows in coverage.items():
        for level in ['ALL','A2','B1','B2']:
            rows=[x for x in allrows if level=='ALL' or x['level']==level];positive=sum(x['positive'] for x in rows);covered=sum(x['covered'] for x in rows);events=sum(x['count'] for x in rows)
            ceiling=float(np.mean([x['ceiling'] for x in rows]));achieved=float(np.mean([x['recall'] for x in rows]))
            tradeoff.append({'architecture':architecture,'target_level':level,'n_samples':len(rows),'positive_reference_events':positive,'covered_reference_events':covered,'candidate_reference_coverage':covered/positive if positive else 0.,'mean_candidate_count':events/len(rows),
                             'candidate_relevance_rate':covered/events if events else 0.,'top5_precision':float(np.mean([x['precision'] for x in rows])),'candidate_conditioned_recall5_ceiling':ceiling,'achieved_recall5':achieved,'achieved_over_ceiling':achieved/ceiling if ceiling else None})
    return {'sources':source_rows,'relations':relation_rows,'transitions':transitions,'coverage':tradeoff,'examples':examples,'candidate_events':candidate_events,'totals':dict(totals)}


def incremental_effects(saved, groups, *, seed=42,resamples=2000):
    """Paired contrasts of existing OOF metrics, clustered by physical image."""
    comparisons=[('proposed','M4','Context criterion included versus disabled'),('proposed','architecture_v1_context','v2 versus v1 Context representation'),
                 ('proposed','context','full model versus Context-only; not an incremental removal'),('M4','M3','Educational criterion included versus disabled')]
    rows=[]
    ids=sorted({sid for _,sid in saved})
    for a,b,interpretation in comparisons:
        cluster=defaultdict(list)
        for sid in ids:
            x=saved[a,sid];y=saved[b,sid]
            if x['group_id']!=y['group_id'] or x['group_id']!=groups[sid]:raise DataLeakageError('Unpaired image groups')
            cluster[x['group_id']].append(x['ndcg']-y['ndcg'])
        if any(len(v)!=3 for v in cluster.values()):raise DataLeakageError('Incomplete CEFR cluster')
        deltas=np.array([np.mean(cluster[g]) for g in sorted(cluster)])[:,None]
        ci=clustered_bootstrap(deltas,seed,resamples)
        rows.append({'comparison':a+' - '+b,'interpretation':interpretation,'metric':'NDCG@5','mean_difference':float(deltas.mean()),'ci95_low':float(ci[0,0]),'ci95_high':float(ci[1,0]),
                     'ci_excludes_zero':bool(ci[0,0]>0 or ci[1,0]<0),'n_image_clusters':len(cluster),'seed':seed,'resamples':resamples,'phase':'development_outer_validation','inference':'diagnostic ordinary percentile CI; not a new selection test'})
    return rows


def run(input_root='results/scientific-coco-v2-development',development_config='configs/experiment.v2.development.json',*,allow_development_references=False):
    """Only original guarded development references may be newly read.

    Existing results are immutable inputs. No scorer, NLP model, neural adapter,
    optimizer or frozen writer is instantiated. The output is a separate directory.
    """
    if not allow_development_references:raise PermissionError('Explicit approval for guarded development-reference access required')
    root=Path(input_root).resolve();configpath=Path(development_config).resolve()
    if root.name!='scientific-coco-v2-development':raise DataLeakageError('Only existing v2 development artifacts accepted')
    config=json.loads(configpath.read_text())
    if config.get('phase')!='development' or config.get('method_version')!='v2':raise DataLeakageError('Original development config required')
    tuning=root/'tuning';output=root/'root_cause'
    if (output/'ROOT_CAUSE_REPORT.md').exists():raise FileExistsError('Completed root-cause results cannot be overwritten')
    manifest=json.loads((tuning/'fold_manifest.json').read_text());binding=json.loads((tuning/'score_cache/binding.json').read_text());protocol=json.loads((tuning/'predeclared_protocol.json').read_text())
    dataset=(configpath.parent/config['dataset_a']).resolve();split=(configpath.parent/config['split_manifest']).resolve()
    if file_hash(dataset)!=manifest['dataset_sha256'] or file_hash(split)!=manifest['original_split_sha256']:raise DataLeakageError('Original development dataset/split changed')
    partition=load_development(dataset,split);require_development(partition);samples=sorted(partition.samples,key=lambda s:s.sample_id)
    ids={s.sample_id for s in samples};groups={s.sample_id:s.group_id for s in samples}
    if groups!=manifest['sample_groups'] or len(ids)!=12000 or len(set(groups.values()))!=4000:raise DataLeakageError('Exact original 4000 development groups required')
    if binding['source_inputs']['dataset_sha256']!=manifest['dataset_sha256'] or binding['source_inputs']['split_sha256']!=manifest['original_split_sha256']:raise DataLeakageError('Score cache dataset/split binding mismatch')
    verification=json.loads((tuning/'verification.json').read_text())
    for filename,sha in verification['artifact_checksums'].items():
        if file_hash(tuning/filename)!=sha:raise DataLeakageError('Completed tuning artifact changed: '+filename)
    selected=json.loads((tuning/'tuning_results.json').read_text());selections={s['fold']:s for s in selected['fold_selections']}
    expected={g:f['fold'] for f in manifest['folds'] for g in f['validation_groups']}
    saved={};input_hashes={str(tuning/f):file_hash(tuning/f) for f in ['per_sample_oof.csv','fold_manifest.json','predeclared_protocol.json','tuning_results.json','paired_comparisons.csv','verification.json','score_cache/binding.json']}
    import csv
    with (tuning/'per_sample_oof.csv').open() as handle:
        for row in csv.DictReader(handle):
            sid=row['sample_id'];method=row['method']
            if sid not in ids or row['phase']!='development_outer_validation' or row['group_id']!=groups[sid] or int(row['fold'])!=expected[groups[sid]]:raise DataLeakageError('OOF row outside approved development fold')
            key=method,sid
            if key in saved:raise DataLeakageError('Duplicate OOF prediction')
            saved[key]={**row,'fold':int(row['fold']),'top5':json.loads(row['top5']),**{c:float(row[c]) for c in METRICS}}
            if not all(math.isfinite(saved[key][c]) and 0<=saved[key][c]<=1 for c in METRICS):raise ValueError('Nonfinite/out-of-bounds OOF metric')
    methods={m for m,_ in saved}
    if len(methods)!=13 or any({sid for m,sid in saved if m==method}!=ids for method in methods):raise DataLeakageError('OOF prediction coverage incomplete')
    original=json.loads((root/'development_evidence/binding.json').read_text())
    if sorted(original['development_ids'])!=sorted(ids) or set(original['selected_groups'])!=set(expected):raise DataLeakageError('Raw source not original development')
    records={};cache_hashes={}
    for file in sorted((tuning/'score_cache').glob('*.json')):
        if file.name=='binding.json':continue
        d=json.loads(file.read_text());payload=d['payload'];g=payload['group_id']
        if g not in expected or g in records or d['binding']!=digest(binding) or d['payload_hash']!=digest(payload):raise DataLeakageError('Score evidence incompatible/duplicate/outside development')
        if file.stem!=digest({'group':g,'binding':digest(binding),'source_payload':_source_payload_hash(root, g, manifest, binding,original)}):raise DataLeakageError('Score evidence filename/source mismatch')
        records[g]=payload;cache_hashes[file.name]=file_hash(file)
    if set(records)!=set(expected):raise DataLeakageError('Development score evidence incomplete')
    output.mkdir(parents=True,exist_ok=True)
    print('Validated 4000 development evidence groups and 12000 OOF samples; no model loading, tuning or held-out access.',flush=True)
    result=analyze(samples,records,selections,saved)
    effects=incremental_effects(saved,groups,seed=protocol['bootstrap_seed'],resamples=protocol['bootstrap_resamples'])
    result['effects']=effects
    for filename,key in [('candidate_source_effects.csv','sources'),('wordnet_expansion_audit.csv','relations'),('prediction_transitions.csv','transitions'),('coverage_noise_tradeoff.csv','coverage'),('diagnostic_examples.csv','examples'),('candidate_events.csv','candidate_events')]:write_csv(output/filename,result[key])
    write_csv(output/'context_incremental_effect.csv',effects)
    write_csv(output/'slot_displacement_scores.csv',score_displacements(samples,records,selections,result['transitions']))
    decision={'phase':'development_diagnostic_only','configuration_frozen':False,'new_search_performed':False,'simplest_supported_evaluated_candidate':'architecture_v1_candidates: five fold-selected criteria with v1 pool and v2 Context',
              'candidate_generation':'retain v1; v2 expansion/pool is not supported by this comparison','context_representation':'v2 advantage not detected on v2 pool; prefer simpler v1 only conditionally, because joint v1 pool + v1 Context was not evaluated',
              'joint_v1_pool_v1_context_evaluated':False,'educational_criterion':'retain conceptually; positive M4-M3 diagnostic contribution','context_criterion':'retain conceptually; small detectable M5-M4 contribution',
              'freeze_next':'none in this task; no joint-control results invented','additional_optimization':'not necessary for diagnosis; targeted nested development fitting would be needed to claim optimized weights for a changed pool or to adopt an unevaluated joint simplification',
              'final_holdout_authorized':False,'limits':['Controls use fixed Proposed-selected weights, not independently optimized ablations.','Architecture choice from OOF diagnostics is exploratory; the same OOF outcomes cannot independently validate a newly selected model.','Independent COCO reference labels are not exhaustive; FP means nonpositive/unjudged.','No joint v1-candidates/v1-Context or Educational removal while retaining Context was evaluated.']}
    atomic_json(output/'architecture_decision.json',decision)
    _figures(output,result)
    _report(output,result,decision)
    # Recheck all immutable input files after diagnostics.
    if any(file_hash(file)!=sha for file,sha in input_hashes.items()):raise DataLeakageError('Input artifacts changed during diagnosis')
    atomic_json(output/'integrity.json',{'phase':'development_only','n_images':4000,'n_samples':12000,'oof_predictions_verified':len(saved),'head_to_head_replay_verified':24000,'common_candidate_scores_identical':True,'fold_weights_identical_between_controls':True,
              'source_cache_hashes_digest':digest(cache_hashes),'input_sha256':input_hashes,'source_sha256':file_hash(__file__),'reference_access':'user-authorized original development labels only; strict loader skips excluded samples before reference/image validation',
              'dataset_sha256':manifest['dataset_sha256'],'split_sha256':manifest['original_split_sha256'],'no_new_tuning':True,'no_new_inference':True,'no_internal_test_evaluation':True,'no_sun_access':True,'no_final_holdout_access_or_metrics':True,'prior_artifacts_unchanged':True})
    return result


def _source_payload_hash(root,group,manifest,binding,original):
    """Validate existing development raw evidence, no image or model file access."""
    if digest(original)!=binding['source_binding_hash']:raise DataLeakageError('Source evidence binding changed')
    key={'binding':digest(original),'group':group,'image_sha256':manifest['image_hashes'][group]}
    raw=json.loads((root/'development_evidence'/(digest(key)+'.json')).read_text())
    if raw['key']!=key or raw['payload_hash']!=digest(raw['payload']):raise DataLeakageError('Raw evidence payload mismatch')
    return raw['payload_hash']


def _figures(output,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=output/'figures';directory.mkdir(exist_ok=True)
    src=[x for x in result['sources'] if x['analysis']=='new_overlapping_family']
    fig,ax=plt.subplots(figsize=(8,4));ax.bar([x['source'] for x in src],[x['retrieved_precision'] or 0 for x in src]);ax.set_ylabel('Reference-positive fraction of retrieved new candidates');ax.tick_params(axis='x',rotation=20);ax.set_ylim(0,1);fig.tight_layout();fig.savefig(directory/'candidate_source_precision.png',dpi=160);plt.close(fig)
    trade=[x for x in result['coverage'] if x['target_level']=='ALL'];fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key,label in zip(axes,['candidate_reference_coverage','top5_precision'],['Candidate reference coverage','Precision@5']):ax.bar([x['architecture'] for x in trade],[x[key] for x in trade]);ax.set_ylabel(label);ax.set_ylim(0,.4)
    fig.tight_layout();fig.savefig(directory/'coverage_vs_noise.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.hist([x['ndcg_delta'] for x in result['transitions']],bins=55);ax.axvline(0,color='black');ax.set_xlabel('OOF NDCG@5: Proposed v2 minus v1-candidate control');ax.set_ylabel('Development samples (three per image)');fig.tight_layout();fig.savefig(directory/'ndcg_transition_distribution.png',dpi=160);plt.close(fig)
    rows=result['effects'][:2];fig,ax=plt.subplots(figsize=(8,3));y=np.arange(len(rows));means=np.array([x['mean_difference'] for x in rows]);lo=np.array([x['ci95_low'] for x in rows]);hi=np.array([x['ci95_high'] for x in rows]);ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt='o');ax.set_yticks(y,[x['comparison'] for x in rows]);ax.axvline(0,color='black');ax.set_xlabel('Paired NDCG@5 difference; image-cluster 95% CI');fig.tight_layout();fig.savefig(directory/'context_incremental_effect.png',dpi=160);plt.close(fig)


def _report(output,result,decision):
    coverage={r['architecture']:r for r in result['coverage'] if r['target_level']=='ALL'};transitions=result['transitions'];totals=result['totals'];new=[x for x in result['sources'] if x['analysis']=='new_overlapping_family'];wn=next(x for x in result['relations'] if x['relation']=='ALL');effects=result['effects']
    useful=max(new,key=lambda x:x['new_positive_coverage_relative_v1']);noise=max(new,key=lambda x:x['fp']);n=len(transitions)
    added=sum(x['added_candidate_ndcg_component'] for x in transitions)/n;removed=sum(x['removed_candidate_ndcg_component'] for x in transitions)/n;shift=sum(x['shared_rank_ndcg_component'] for x in transitions)/n;delta=sum(x['ndcg_delta'] for x in transitions)/n
    lines=['# DEVELOPMENT-only v2 candidate root-cause analysis','',
           'Existing grouped OOF development predictions only: 4,000 images / 12,000 A2/B1/B2 samples. User-authorized guarded access to original development reference labels was required because persisted caches contain no word-level reference labels. No internal references/images, SUN397, blind-holdout files, model loading, new optimization, normalization fitting or freeze were used. All prior artifacts remain unchanged.','',
           'The background 24.33% coverage / 11.11 candidates describes the earlier **three-expansion** architecture. This head-to-head uses the actually selected **one-expansion** pool; its statistics below must not be confused with the earlier diagnostics.','',
           '## A. Why higher coverage reduced NDCG','',
           f'Common candidates have exactly equal five criterion scores and both controls use exactly the same fold-selected weights. Thus weight changes and Context-score changes cannot cause this head-to-head difference. Mean NDCG difference is {delta:.9f}. Algebraic accounting: added-word positive DCG contribution {added:+.9f}; removed-word contribution {removed:+.9f}; shared-word rank/cutoff contribution {shift:+.9f}. Their sum is the observed difference. Added nonpositive words have zero direct DCG contribution but push positive shared words down or out of Top-5. This decomposition is not an independent causal allocation among overlapping provenance sources.','',
           '## B–D. Source and WordNet effects','',
           f'The most new reference-positive coverage memberships belong to **{useful["source"]}** ({useful["new_positive_coverage_relative_v1"]:,}); the most retrieved-new FP memberships belong to **{noise["source"]}** ({noise["fp"]:,}). These families overlap and should not be summed.','',
           '| New source family | Candidate/level events | Positive coverage | Top-5 entries | TP | FP | Retrieved precision | FP slot pairs with lost v1 TP |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in new:lines.append(f'| {x["source"]} | {x["candidate_level_events"]} | {x["new_positive_coverage_relative_v1"]} | {x["top5_entries"]} | {x["tp"]} | {x["fp"]} | {(x["retrieved_precision"] or 0):.6f} | {x["fp_entries_paired_with_lost_v1_tp"]} |')
    lines+=['',f'WordNet expansion: {wn["unique_word_types"]:,} distinct lexical types, {wn["unique_image_word_events"]:,} unique image/word events, {wn["candidate_level_events"]:,} candidate/level events; {wn["reference_positive_coverage_events"]:,} reference-positive memberships; {wn["top5_entries"]:,} Top-5 entries = {wn["tp"]:,} TP + {wn["fp"]:,} FP. Retrieved precision {wn["retrieved_precision"]:.6f}.','',
            '| Relation | Candidate/level events | Positive | Top-5 | TP | FP |','|---|---:|---:|---:|---:|---:|']
    for x in result['relations']:
        if x['relation']!='ALL':lines.append(f'| {x["relation"]} | {x["candidate_level_events"]} | {x.get("reference_positive_coverage_events",0)} | {x["top5_entries"]} | {x["tp"]} | {x["fp"]} |')
    lines+=['',
            'Synonyms and immediate hypernyms are recorded; hyponyms are not generated. Relation memberships can overlap when several anchors generate one lemma. First-sense selection is explicitly uncertain; it does not perform word-sense disambiguation. Immediate hypernyms are broader than their anchor in the recorded sense, but ontology depth, human genericness judgments and confirmed sense-error rates are unavailable in saved evidence. Low reference relevance cannot alone prove semantic invalidity. Representative stored anchor/synset/caption examples are in diagnostic_examples.csv; inspect them as hypotheses, never as a blacklist or tuning input.','',
            'Source effects distinguish overlapping primitive tags (plus original-v1 membership), exact membership combinations (an exclusive partition), exclusive single-source events, and new-only collapsed families/combinations. Unique lexical types, physical image/word events and three-level candidate events have different denominators. Coverage counts are positive (sample,word) memberships. Slot displacement pairs entering and exiting words by their respective ranks, including nonpositive exits; this is a deterministic descriptive matching, not uniquely identifiable causal attribution.','',
            '## E–F. Head-to-head transitions','',
            '| Outcome | Samples | Fraction |','|---|---:|---:|']
    for key in ['improved','unchanged','worsened']:lines.append(f'| {key} | {totals[key]} | {totals[key]/n:.6f} |')
    lines+=['',f'Top-5 positive words gained: {totals["tp_gained"]:,}; lost: {totals["tp_lost"]:,}; net: {totals["tp_gained"]-totals["tp_lost"]:+,}. These count changed word memberships, not independently judged mistakes.','',
            '| Primary descriptive mechanism among worsened samples | Count | Fraction of worsened |','|---|---:|---:|']
    for key in ['added_expansion_displaced_TP','added_caption_POS_displaced_TP','removed_v1_TP','other_grade_or_rank_change']:
        lines.append(f'| {key} | {totals.get(key,0)} | {totals.get(key,0)/max(1,totals["worsened"]):.6f} |')
    lines+=['','Priority labels do not establish single causes; row-level expansion/POS flags and algebraic contributions remain available in prediction_transitions.csv. Context-score-change and weight-change causes are zero by verified design. Other includes graded relevance/order changes without a binary TP loss and new structured-context/other entrants.','',
            '## G. Coverage versus noise','',
            '| Pool | Coverage | Mean candidates | Candidate relevance rate | P@5 | Recall@5 ceiling | Achieved R@5 | Achieved/ceiling |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,x in coverage.items():lines.append(f'| {a} | {x["candidate_reference_coverage"]:.6f} | {x["mean_candidate_count"]:.6f} | {x["candidate_relevance_rate"]:.6f} | {x["top5_precision"]:.6f} | {x["candidate_conditioned_recall5_ceiling"]:.6f} | {x["achieved_recall5"]:.6f} | {x["achieved_over_ceiling"]:.6f} |')
    lines+=['','Coverage/relevance rates use micro event denominators; ceilings and achieved recall are macro means (empty references score zero). Efficiency is ratio of the two macro means, not mean per-sample ratios. CEFR-level breakdowns are in coverage_noise_tradeoff.csv.','',
            '## H–I. Context and Educational contributions','',
            '| Existing OOF contrast | NDCG difference | Image-cluster 95% CI | Excludes zero |','|---|---:|---|---|']
    for x in effects:lines.append(f'| {x["comparison"]} | {x["mean_difference"]:+.9f} | [{x["ci95_low"]:+.9f}, {x["ci95_high"]:+.9f}] | {x["ci_excludes_zero"]} |')
    lines+=['',
            'Context has a **small statistically detectable criterion contribution** against M4 under this conditional development comparison. The v2-versus-v1 Context representation difference is not detectable: the evidence supports a small contribution, not a clear benefit from the more elaborate extractor. Full-model versus Context-only is not an incremental removal test. M4–M3 tests Educational without Context and with renormalized active weights; it does not prove its incremental value in the full five-criterion model. Bootstrap repeats the existing 2,000-resample seed-42 image-cluster procedure, preserving all three levels. Ordinary intervals are diagnostic, not authorization for post-hoc model selection; fitted-model and overlapping-training uncertainty remain.','',
            '## J–O. Minimal architecture and freeze boundary','',
            '**J.** Among actually evaluated controls, retain the v1 candidate pool with the existing five-criterion ranking (the v1-candidate control still uses v2 Context). It has the strongest observed development NDCG. Selecting it from these diagnostics is exploratory; the same OOF results cannot independently validate a new selected architecture.','',
            '**K.** Retaining v1 candidate generation is supported; unfiltered bounded expansion is not supported by this fixed-weight head-to-head. The gain in coverage is outweighed by retrieval competition under current scores.','',
            '**L.** No clear evidence justifies v2 Context over v1 on the tested v2 pool. Simpler v1 Context is a reasonable development simplification candidate, but the joint v1 pool + v1 Context architecture was **not evaluated**. Do not invent its metrics or assume isolated substitutions combine additively.','',
            '**M.** Educational and Context remain conceptually defensible criteria. Educational has a positive conditional M4–M3 result; Context has a small positive M5–M4 result. Small weights do not justify deleting thesis criteria, and these comparisons do not establish human educational benefit.','',
            '**N.** Freeze nothing in this diagnostic task. No configuration or parameters were changed. The previous unsupported v2 freeze decision remains unchanged.','',
            '**O.** Another optimization run is unnecessary for root-cause diagnosis. If a changed candidate pool must be claimed as independently optimized, or the unevaluated joint simplification adopted, a separately specified targeted grouped development procedure is needed. This does not justify a broad post-hoc search, reuse of internal/SUN/holdout outcomes, or further optimization in this task.','',
            '## Thesis interpretation and limitations','',
            'Report the unfavorable architecture result directly: more coverage and more candidates did not improve Top-5 NDCG. A larger pool exposes the same ranker to additional high-scoring nonpositive words; CEFR suitability and semantic compatibility can give generic/sense-ambiguous expansions competitive scores without direct visual evidence. Saved relation examples and score contributions illustrate this mechanism, not a confirmed semantic-error taxonomy. The one-expansion cap limits quantity but does not resolve sense or teaching-grounding quality.','',
            'Five-criterion ranking remains defensible as a method hypothesis with measurable conditional contributions, but extractor complexity and lexical expansion have not demonstrated an independent advantage here. References are independent but incomplete and CEFR-filtered; nonpositive candidates can be useful words. Candidate/level observations are correlated, primitive source memberships overlap, slot pairing is not causal, ablations keep fixed selected weights, and WeightedSum semantic exact-tie breaking means M1 differs from the pure Visual baseline. No educational learning outcome or final-test generalization claim is made.','',
            '**P.** No new internal-test, SUN397 or final-holdout evaluation/access; no final-holdout metrics.','',
            '**Q.** Integrity checks verify original development IDs/folds/hashes, immutable upstream artifacts, raw and derived cache payloads/bindings, exact head-to-head Top-5/metric replay, and identical shared scores/weights. Synthetic unit tests cover score invariants, algebraic DCG accounting, TP turnover, source exclusivity, bootstrap grouping and forbidden input boundaries. Actual test results are recorded separately in TEST_RESULTS.md and integrity.json.','',
            'Reproduce this diagnostic (completed outputs are protected from overwrite):','',
            '```bash','.venv-v2/bin/python scripts/analyze_v2_root_cause.py --allow-development-references','.venv-v2/bin/python -m pytest -q -m \'not integration\'','```','',
            'Outputs: the seven requested CSV/JSON/report files, candidate_events.csv, diagnostic_examples.csv, integrity.json, and four figures in figures/. No original result file is rewritten.']
    (output/'ROOT_CAUSE_REPORT.md').write_text('\n'.join(lines)+'\n')


def score_displacements(samples,records,selections,transitions):
    """Explain existing slot turnover using fixed weighted contributions only."""
    lookup={s.sample_id:s for s in samples};rows=[]
    for t in transitions:
        s=lookup[t['sample_id']];selection=selections[t['fold']];values=records[s.group_id]['variants'];level=s.target_level.value
        a=values['v1_candidates|'+level];b=values[selection['parameter']+'|'+level]
        x=dict(zip(a['words'],a['scores']));y=dict(zip(b['words'],b['scores']));sources=dict(zip(b['words'],b['sources']));evidence=dict(zip(b['words'],b['expansion_evidence']))
        weights=[selection['weights'][c] for c in CRITERIA]
        old=t['top5_v1'];new=t['top5_v2'];entrants=[w for w in new if w not in old];exits=[w for w in old if w not in new]
        for entry,exit in zip(entrants,exits):
            row={'sample_id':s.sample_id,'group_id':s.group_id,'target_level':level,'fold':t['fold'],'entrant':entry,'exit':exit,'entrant_new_candidate':entry not in x,
                 'entrant_reference_grade':s.reference_relevance.get(entry,0),'exit_reference_grade':s.reference_relevance.get(exit,0),'entrant_sources':sources[entry],'expansion_evidence':evidence[entry]}
            margin=0.
            for j,c in enumerate(CRITERIA):
                contribution=(y[entry][j]-x[exit][j])*weights[j];margin+=contribution
                row['entrant_'+c]=y[entry][j];row['exit_'+c]=x[exit][j];row['weighted_margin_'+c]=contribution
            row['final_score_margin']=margin;rows.append(row)
    return rows
