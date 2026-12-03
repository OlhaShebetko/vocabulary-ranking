"""Scientific diagnostic arithmetic; no neural inference or test-driven selection."""
from collections import Counter
import json
from pathlib import Path

import pytest
from test_full_protocol import protocol_config
from test_research_config import factory, config
from test_pipeline_integration import pipeline
from test_experiments import data
from vocabulary_ranking.evaluation.diagnostics import (
    retrieval_counts,describe,correlation,aggregate_counts,qualitative_selection,error_category,analyze)


def test_local_confusion_universe_and_padding():
    c=retrieval_counts(['cup','table'],{'cup':2,'chair':1,'abstract':0},['cup','table','dog'])
    assert (c['tp'],c['fp'],c['fn'],c['tn_conditional'])==(1,1,1,1)
    assert c['missing_slots']==3
    assert c['max_recall_at_k']==1
    assert c['oracle_recall_at_k']==.5
    assert c['oracle_precision_at_k']==.2
    assert len(set(c['TP']+c['FP']+c['FN']+c['TN_conditional']))==4


def test_empty_references_not_undefined_or_perfect():
    c=retrieval_counts([],{},[])
    assert c['tp']==c['fp']==c['fn']==c['tn_conditional']==0
    assert c['max_recall_at_k']==0 and c['missing_slots']==5


def test_reference_size_ceiling():
    c=retrieval_counts(['a','b'],{str(i):1 for i in range(20)},['a','b'])
    assert c['max_recall_at_k']==.25
    with pytest.raises(ValueError):retrieval_counts(['a','a'],{},['a'])


def test_macro_micro_distinction_and_fixed_k():
    rows=[]
    for words,rel in [(['a'],{'a':1}),(['b','c'],{'b':1,'x':1,'y':1})]:
        c=retrieval_counts(words,rel,words)
        rows.append({'sample':{'group_id':str(len(rows))},'counts':c,'metrics':{'proposed':{
            'precision':c['tp']/5,'recall':c['tp']/c['reference_size'],'f1':0,'ndcg':0,'average_precision':0}}})
    a=aggregate_counts(rows)
    assert a['micro_precision_retrieved']==pytest.approx(2/3)
    assert a['micro_precision_at_5_slots']==.2
    assert a['micro_recall']==.5
    assert a['macro_recall']==pytest.approx(2/3)


def test_correlations_constant_and_ranked_ties():
    assert correlation([1,1],[2,3]) is None
    assert correlation([1,2,3],[6,4,2])==pytest.approx(-1)
    assert correlation([1,1,3],[2,2,9],spearman=True)==pytest.approx(1)
    assert describe([0,1])['variance']==.25


def test_qualitative_image_sampling_reproducible_and_grouped():
    rows=[{'scenario':'internal_test','sample':{'group_id':f'image{i:03}'},
           'metrics':{'proposed':{'ndcg':i/90}}} for i in range(90) for _ in range(3)]
    first=qualitative_selection(rows)
    assert first==qualitative_selection(list(reversed(rows)))
    assert len(first)==60 and Counter(first.values())=={'high':20,'medium':20,'low':20}
    assert max(int(g[5:]) for g,b in first.items() if b=='low')<min(int(g[5:]) for g,b in first.items() if b=='high')


def test_error_evidence_not_human_correctness():
    row={'raw_scores':{'visual':0,'cefr':.3},'breakdown':{'cefr':{'word_level':'A1'},'context':{'sub_scores':{'direct_object':.9,'caption':1}}}}
    s={'by_word':{'cup':row},'sample':{'reference_relevance':{'cup':0}},'rankings':{'semantic':['cup']}}
    assert error_category('cup','FP',s,set(),set())[0]=='reference_cefr_window_exclusion'
    s['sample']['reference_relevance']={}
    assert error_category('cup','FP',s,set(),set())[0]=='absent_annotation_model_supported_human_review'
    assert error_category('cup','FP',s,{'cup'},set())[0]=='annotation_present_but_resource_excluded'
    assert error_category('missing','FN',s,set(),set())[0]=='not_generated'


def test_existing_diagnostic_output_not_overwritten(tmp_path):
    root=tmp_path/'experiment';root.mkdir();output=root/'diagnostics';output.mkdir()
    marker=output/'keep';marker.write_text('original')
    with pytest.raises(FileExistsError):analyze(root,'missing_a','missing_b','missing_split')
    assert marker.read_text()=='original'


def test_read_only_full_artifact_reconstruction(protocol_config,factory,tmp_path,monkeypatch):
    """Use a tiny completed mocked experiment; no diagnostic can alter its outputs."""
    from test_full_protocol import FullExperimentProtocol
    import vocabulary_ranking.evaluation.diagnostics as module
    from vocabulary_ranking.evaluation.checkpoints import file_hash
    FullExperimentProtocol(protocol_config,pipeline_factory=factory).run()
    original={p:file_hash(p) for p in protocol_config.output_dir.rglob('*') if p.is_file()}
    observed=[]
    def summarize(states,*args): observed.extend(states)
    monkeypatch.setattr(module,'_summarize',summarize)
    module.analyze(protocol_config.output_dir,protocol_config.dataset_a,protocol_config.dataset_b,protocol_config.split_manifest)
    assert len(observed)==5
    assert all(file_hash(p)==h for p,h in original.items())
    assert not any(s['scenario']=='development' for s in observed)
    verified=json.loads((protocol_config.output_dir/'diagnostics/verification.json').read_text())
    assert verified['neural_inference_executed'] is False
    assert verified['metric_comparisons_verified']==125


def test_fixed_sun_rank_displacement_uses_existing_weighted_terms(tmp_path):
    from vocabulary_ranking.config import RankingWeights
    from vocabulary_ranking.evaluation.diagnostics import _sun_pairwise_displacements
    words={word:{'normalized_scores':{'visual':v,'semantic':s,'cefr':c,'educational':0,'context':0},
                 'breakdown':{'cefr':{'word_level':level}}}
           for word,v,s,c,level in [('scene',0,.9,0,'A1'),('object',1,.5,1,None)]}
    state={'scenario':'cross_domain_test','sample':{'sample_id':'sun/B2','target_level':'B2','reference_relevance':{'scene':1}},
           'rankings':{'semantic':['scene','object'],'proposed':['object','scene']},'by_word':words}
    summary=_sun_pairwise_displacements(tmp_path,[state],RankingWeights())
    assert summary['n_pairs']==1
    assert summary['largest_positive_contribution_counts']=={'visual':1}
    assert summary['mean_weighted_nonreference_minus_reference_gap']['semantic']==pytest.approx(-.1)
    assert summary['neutral_unknown_cefr_nonreference_pairs']==1
