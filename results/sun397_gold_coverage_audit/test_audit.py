"""Synthetic gold-coverage and clustered bootstrap tests; no real dataset I/O."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('gold_coverage_audit',Path(__file__).with_name('run_audit.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture(prefix='a'):
    rows=[]
    for i,gold in enumerate(((1,0,0),(2,2,0))):
        for level,count in zip(('A2','B1','B2'),gold):
            value=1.0 if i==0 and count else 0.0
            rows.append({'sample_id':f'{prefix}{i}_{level}','image_id':f'{prefix}{i}',
                'target_level':level,'image_sha256':f'hash{prefix}{i}','positive_gold_count':count,
                **{metric:value for metric in m.METRICS}})
    return rows


def test_record_and_image_counts_and_complete_variants():
    rows=fixture();m.validate_groups(rows,6,2)
    with pytest.raises(m.DataLeakageError):m.validate_groups(rows,9,3)
    with pytest.raises(m.DataLeakageError):m.validate_groups(rows+[rows[0]],7,2)
    rows[1]['target_level']='A2'
    with pytest.raises(m.DataLeakageError):m.validate_groups(rows,6,2)


def test_positive_only_filter_and_counts():
    rows=fixture()
    assert len(m.nonempty(rows))==3
    assert len(m.nonempty(rows,2))==2
    assert m.nonempty(rows,3)==[]
    assert m.summary(m.nonempty(rows),6)['n_images']==2
    assert m.summary(m.nonempty(rows),6)['fraction_of_original_records']==.5
    assert m.summary([],6)['precision'] is None


def test_full_and_nonempty_zero_dilution_identity():
    rows=fixture();full=m.summary(rows,6);ne=m.summary(m.nonempty(rows),6)
    for metric in m.METRICS:
        assert full[metric]==pytest.approx(ne[metric]*.5)


def test_empty_positive_dictionary_metrics_all_zero():
    assert m.scalar_metrics(['word','other'],{})==(0,0,0,0,0)
    assert m.scalar_metrics(['word','other'],{'word':0})==(0,0,0,0,0)


def test_same_ranking_metrics_recomputed_without_tuning():
    ranking=['unjudged','gold'];reference={'gold':2}
    metrics=m.scalar_metrics(ranking,reference)
    assert metrics[0]==.2 and metrics[1]==1 and metrics[2]==pytest.approx(1/3)
    assert metrics[4]==.5
    assert ranking==['unjudged','gold'] and reference=={'gold':2}


def test_cluster_ratio_not_unweighted_image_means():
    rows=fixture();keys,totals,counts=m.cluster_arrays(rows)
    observed=m.draw_statistics(totals,counts,np.array([0,1]))
    assert observed[1,0]==pytest.approx(1/3)
    assert observed[1,0]!=.5
    assert observed[0,0]==pytest.approx(1/6)
    assert m.draw_statistics(totals,counts,np.array([0,0]))[1,0]==1


def test_bootstrap_deterministic_and_paired_filtering():
    rows=fixture();a=m.bootstrap(rows,fixture('b'),seed=42,resamples=20)
    b=m.bootstrap(rows,fixture('b'),seed=42,resamples=20)
    assert np.array_equal(a,b)
    assert a.shape==(20,2,2,5)
    assert np.isfinite(a).all()
    assert (a[:,:,1]>=a[:,:,0]).all()


def test_cross_dataset_leakage_rejected():
    a=fixture();b=fixture('b');m.validate_independence(a,b)
    b[0]['image_sha256']=a[0]['image_sha256']
    with pytest.raises(m.DataLeakageError):m.validate_independence(a,b)


def test_duplicate_hash_across_groups_rejected():
    rows=fixture()
    for r in rows:r['image_sha256']='same'
    with pytest.raises(m.DataLeakageError):m.validate_groups(rows,6,2)


def test_examples_distinguish_explicit_zero_and_unjudged():
    rows=[];candidates={}
    for i in range(12):
        reference={'positive':1 if i>=6 else 0,'zero':0}
        for level in ('A2','B1','B2'):
            sid=f'g{i}_{level}'
            rows.append({'sample_id':sid,'image_id':f'g{i}','image':'synthetic','category':'scene',
                'target_level':level,'has_positive_gold':i>=6,'positive_gold_count':int(i>=6),
                'positive_reference_words':['positive'] if i>=6 else [],'_reference_relevance':reference,
                'full_ranking':['positive','zero','unjudged'],'ranking_status':'exact_cached_active_scores'})
            candidates[sid]={w:{'candidate':{'sources':['caption']},'normalized_scores':{'semantic':.6}}
                for w in ('positive','zero','unjudged')}
    result=m.examples(rows,candidates)
    assert len(result)==36 and len({r['image_id'] for r in result})==12
    for r in result:
        assert r['unjudged_top5_words']==['unjudged']
        assert 'zero' in r['explicit_zero_grade_top5_words']
        assert [e['word'] for e in r['potential_semantic_support_model_only']]==['unjudged']
