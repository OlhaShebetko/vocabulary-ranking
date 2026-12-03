"""Synthetic root-cause diagnostics; no real datasets/model/held-out access."""
from types import SimpleNamespace
import math
import numpy as np
import pytest

from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.v2.root_cause import analyze,compare_sample,rank_record,incremental_effects,run,families,score_displacements,_source_payload_hash


def record(words,visual,sources=None):
    return {'words':words,'scores':[[v,.5,.5,.5,.5] for v in visual],
            'sources':sources or [['detector'] for _ in words],
            'expansion_evidence':[([{'relation':'immediate_hypernym','anchor':'a','synset':'a.n.01'}] if word=='z' else []) for word in words]}


def test_addition_displaces_positive_and_dcg_accounting():
    a=record(['a','b','c','d','e'],[.7,.6,.5,.4,.3]);b=record(['a','b','c','d','e','z'],[.7,.6,.5,.4,.3,.9])
    result=compare_sample(a,b,[1,0,0,0,0],{'e':3})
    assert result['outcome']=='worsened' and result['tp_lost']=={'e'}
    assert result['tp_gained']==set() and result['displacing_entries']=={'z'}
    assert result['delta']==pytest.approx(-1/math.log2(6))
    assert result['added_ndcg']==0 and result['removed_ndcg']==0
    assert result['shared_rank_ndcg']==pytest.approx(result['delta'])


def test_new_positive_and_removed_positive_decomposition():
    a=record(['a','b'],[.8,.4]);b=record(['a','good'],[.8,.9])
    result=compare_sample(a,b,[1,0,0,0,0],{'a':1,'b':1,'good':3})
    assert result['added_ndcg']>0 and result['removed_ndcg']<0
    assert result['delta']==pytest.approx(result['added_ndcg']+result['removed_ndcg']+result['shared_rank_ndcg'])
    assert result['tp_gained']=={'good'} and result['tp_lost']=={'b'}


def test_changed_common_scores_fail_closed():
    a=record(['a'],[.8]);b=record(['a'],[.7])
    with pytest.raises(ValueError,match='common criterion'):compare_sample(a,b,[1,0,0,0,0],{'a':1})


def test_scores_weights_bounds_and_ties():
    a=record(['z','a'],[.5,.5]);a['scores'][0][1]=.7
    assert rank_record(a,[1,0,0,0,0])[0]==['z','a']
    a['scores'][1][1]=.7
    assert rank_record(a,[1,0,0,0,0])[0]==['a','z']
    for bad in [float('nan'),float('inf'),1.2,-.1]:
        b=record(['b'],[bad])
        with pytest.raises(ValueError):rank_record(b,[1,0,0,0,0])
    with pytest.raises(ValueError):rank_record(a,[.1,.1,.1,.1,.1])


def test_empty_reference_and_empty_candidate():
    a=record([],[]);b=record(['a'],[.8])
    c=compare_sample(a,b,[1,0,0,0,0],{})
    assert c['outcome']=='unchanged' and c['delta']==0 and not c['tp_lost']


def test_source_overlap_exclusive_counts_and_wordnet():
    a=record(['a','b','c','d','e'],[.7,.6,.5,.4,.3]);b=record(['a','b','c','d','e','z'],[.7,.6,.5,.4,.3,.9],[['detector','caption_noun']]*5+[['lexical_expansion']])
    samples=[];variants={};saved={}
    for level in ['A2','B1','B2']:
        s=SimpleNamespace(sample_id='image_'+level,group_id='image',target_level=SimpleNamespace(value=level),reference_relevance={'e':3});samples.append(s)
        variants['p|'+level]=b;variants['v1_candidates|'+level]=a
        comp=compare_sample(a,b,[1,0,0,0,0],s.reference_relevance)
        for method,top,ndcg in [('proposed',comp['top_v2'],comp['ndcg_v2']),('architecture_v1_candidates',comp['top_v1'],comp['ndcg_v1'])]:saved[method,s.sample_id]={'fold':0,'top5':top,'ndcg':ndcg}
    result=analyze(samples,{'image':{'variants':variants,'caption':'a caption'}},{0:{'parameter':'p','weights':dict(zip(['visual','semantic','cefr','educational','context'],[1,0,0,0,0]))}},saved)
    overlapping=[x for x in result['sources'] if x['analysis']=='overlapping'];exclusive=[x for x in result['sources'] if x['analysis']=='exclusive_membership_combination']
    assert sum(x['candidate_level_events'] for x in exclusive)==18
    assert sum(x['candidate_level_events'] for x in overlapping)>18
    expansion=next(x for x in overlapping if x['source']=='lexical_expansion')
    assert expansion['top5_entries']==3 and expansion['fp']==3 and expansion['tp']==0
    assert expansion['unique_word_types']==1 and expansion['unique_image_word_events']==1
    assert expansion['percent_new_entries_paired_with_lost_v1_tp']==100
    assert expansion['fp_entries_paired_with_lost_v1_tp']==3
    assert result['totals']['tp_lost']==3 and result['totals']['tp_gained']==0
    assert all(x['primary_mechanism']=='added_expansion_displaced_TP' for x in result['transitions'])
    assert result['coverage'][0]['achieved_over_ceiling']==1
    assert next(x for x in result['relations'] if x['relation']=='hyponym')['candidate_level_events']==0
    saved['proposed','image_A2']['top5']=['invented']
    with pytest.raises(ValueError,match='OOF replay'):analyze(samples,{'image':{'variants':variants,'caption':'a caption'}},{0:{'parameter':'p','weights':dict(zip(['visual','semantic','cefr','educational','context'],[1,0,0,0,0]))}},saved)
    for s in samples:
        s.reference_relevance['z']=1
        comp=compare_sample(a,b,[1,0,0,0,0],s.reference_relevance)
        for method,top,ndcg in [('proposed',comp['top_v2'],comp['ndcg_v2']),('architecture_v1_candidates',comp['top_v1'],comp['ndcg_v1'])]:saved[method,s.sample_id]={'fold':0,'top5':top,'ndcg':ndcg}
    result=analyze(samples,{'image':{'variants':variants,'caption':'a caption'}},{0:{'parameter':'p','weights':dict(zip(['visual','semantic','cefr','educational','context'],[1,0,0,0,0]))}},saved)
    relation=next(x for x in result['relations'] if x['relation']=='ALL')
    assert relation['exclusive_single_source_positive_coverage_events']==3
    assert relation['new_top5_tp']==3 and relation['new_top5_fp']==0


def test_clustered_effects_deterministic_and_complete():
    saved={};groups={}
    for group in ['g1','g2']:
        for level in ['A2','B1','B2']:
            sid=group+'_'+level;groups[sid]=group
            for method,score in [('proposed',.5),('M4',.4),('M3',.3),('architecture_v1_context',.5),('context',.2)]:saved[method,sid]={'group_id':group,'ndcg':score}
    a=incremental_effects(saved,groups,resamples=50);assert a==incremental_effects(saved,groups,resamples=50)
    assert a[0]['mean_difference']==pytest.approx(.1) and a[0]['ci_excludes_zero']
    assert not a[1]['ci_excludes_zero'] and a[0]['n_image_clusters']==2
    del saved['M4','g1_A2']
    with pytest.raises(KeyError):incremental_effects(saved,groups,resamples=50)


def test_forbidden_sources_rejected_before_read(tmp_path):
    for name in ['scientific-coco-sun-v1','final_holdout_v2','internal_test','SUN397']:
        with pytest.raises(DataLeakageError):run(tmp_path/name,tmp_path/'nonexistent.json',allow_development_references=True)
    with pytest.raises(PermissionError):run()


def test_family_mapping_without_word_blacklist():
    assert families(['caption_noun','caption_verb','context_roles','lexical_expansion'])=={'caption','structured_context','lexical_expansion'}


def test_fixed_score_displacement_contributions():
    a=record(['a'],[.4]);b=record(['a','z'],[.4,.8],[['detector'],['lexical_expansion']])
    s=SimpleNamespace(sample_id='g_A2',group_id='g',target_level=SimpleNamespace(value='A2'),reference_relevance={'a':1})
    weights=dict(zip(['visual','semantic','cefr','educational','context'],[1,0,0,0,0]))
    rows=score_displacements([s],{'g':{'variants':{'v1_candidates|A2':a,'p|A2':b}}},{0:{'weights':weights,'parameter':'p'}},[{'sample_id':'g_A2','fold':0,'top5_v1':['a'],'top5_v2':['z']}])
    assert rows[0]['final_score_margin']==pytest.approx(.4)
    assert rows[0]['weighted_margin_visual']==pytest.approx(.4)
    assert sum(rows[0]['weighted_margin_'+c] for c in weights)==pytest.approx(rows[0]['final_score_margin'])
    assert rows[0]['entrant_reference_grade']==0 and rows[0]['exit_reference_grade']==1


def test_raw_development_evidence_tampering_rejected(tmp_path):
    import json
    from vocabulary_ranking.evaluation.checkpoints import digest
    directory=tmp_path/'development_evidence';directory.mkdir()
    original={'source':'synthetic'};binding={'source_binding_hash':digest(original)};manifest={'image_hashes':{'g':'sha'}}
    key={'binding':digest(original),'group':'g','image_sha256':'sha'};payload={'caption':'synthetic'}
    file=directory/(digest(key)+'.json');file.write_text(json.dumps({'key':key,'payload':payload,'payload_hash':digest(payload)}))
    assert _source_payload_hash(tmp_path,'g',manifest,binding,original)==digest(payload)
    altered={'key':key,'payload':{'caption':'changed'},'payload_hash':digest(payload)};file.write_text(json.dumps(altered))
    with pytest.raises(DataLeakageError,match='payload mismatch'):_source_payload_hash(tmp_path,'g',manifest,binding,original)
    with pytest.raises(DataLeakageError,match='binding changed'):_source_payload_hash(tmp_path,'g',manifest,binding,{'source':'changed'})
