"""Synthetic grouped selection/metric/cache/freeze invariants; no neural calls."""
from dataclasses import replace,FrozenInstanceError
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image

from vocabulary_ranking.v2.validation import RankingTable,grouped_folds,search_bank,clustered_bootstrap,image_cluster_means
from vocabulary_ranking.v2.tuning import FrozenV2Candidate,fit_training
from vocabulary_ranking.v2.replay import verify_binding
from vocabulary_ranking.v2.method import V2Config
from vocabulary_ranking.evaluation.checkpoints import file_hash
from vocabulary_ranking.evaluation.metrics import precision_at_k,recall_at_k,f1_at_k,ndcg_at_k,average_precision
from vocabulary_ranking.models import CriterionScores
from vocabulary_ranking.config import RankingWeights
from vocabulary_ranking.ranking.ranker import WeightedSumRanker
from vocabulary_ranking.ranking.strategies import BaselineVisual
from vocabulary_ranking.datasets.schema import DatasetMetadata,ExperimentDataset,ExperimentSample,DatasetPartition,Split,DatasetRole,DataLeakageError
from vocabulary_ranking.datasets.research import ExperimentConfig


@pytest.fixture
def development(tmp_path):
    samples=[]
    for i in range(10):
        image=tmp_path/f'{i}.png';Image.new('RGB',(3,2),(i*20,5,7)).save(image)
        for level in ('A2','B1','B2'):
            samples.append(ExperimentSample(f'{i}_{level}',image,level,('cat','dog'),{'cat':3,'dog':1},group_id=str(i),image_sha256=file_hash(image)))
    data=ExperimentDataset(DatasetMetadata('Dataset A','fixture','development_source','synthetic',len(samples)),tuple(samples))
    return DatasetPartition(data,Split.DEVELOPMENT,data.samples)


def test_grouped_folds_repeatable_and_complete(development):
    folds=grouped_folds(development)
    assert folds==grouped_folds(development)
    assert all(len(f)==2 for f in folds)
    assert len(set(g for f in folds for g in f))==10
    for validation in folds:
        training={s.group_id for s in development.samples}-set(validation)
        assert not training&set(validation)
        assert sum(s.group_id in validation for s in development.samples)==6


def test_duplicate_image_hash_rejected(development):
    rows=tuple(replace(s,image=development.samples[0].image,image_sha256=development.samples[0].image_sha256) for s in development.samples)
    dataset=replace(development.dataset,samples=rows)
    with pytest.raises(DataLeakageError):grouped_folds(DatasetPartition(dataset,Split.DEVELOPMENT,rows))


@pytest.mark.parametrize('role,split',[(DatasetRole.DEVELOPMENT_SOURCE,Split.INTERNAL_TEST),(DatasetRole.EXTERNAL_TEST,Split.CROSS_DOMAIN_TEST),(DatasetRole.FINAL_BLIND_HOLDOUT,Split.FINAL_BLIND_HOLDOUT)])
def test_all_tuning_entries_reject_heldout_before_score_or_file_access(development,role,split):
    dataset=replace(development.dataset,metadata=replace(development.dataset.metadata,dataset_role=role))
    forbidden=DatasetPartition(dataset,split,dataset.samples)
    with pytest.raises(DataLeakageError):grouped_folds(forbidden)
    with pytest.raises(DataLeakageError):fit_training(forbidden,None,None,None,None)
    with pytest.raises(DataLeakageError):verify_binding({},forbidden,None,None,None,None,None,None)


def test_bank_seed_determinism_bounds_and_zero_support():
    first=search_bank([42,43],8,[.25,.25,.2,.15,.15]);second=search_bank([42,43],8,[.25,.25,.2,.15,.15])
    assert np.array_equal(np.array([r[2] for r in first]),np.array([r[2] for r in second]))
    assert all(np.min(w)>=0 and abs(w.sum()-1)<1e-12 for _,_,w in first)
    assert any(w[4]==0 for _,_,w in first) and any(w[4]==1 for _,_,w in first)


def test_vectorized_ranking_and_metrics_match_existing_implementation():
    records=[{'words':['dog','cat','unjudged'],'scores':[[.1,.8,.4,.9,0],[.1,.9,1,.2,.5],[0,.5,.5,.3,.2]]}, {'words':[],'scores':[]}, {'words':['cat'],'scores':[[0]*5]}]
    samples=[SimpleNamespace(reference_relevance={'cat':3,'dog':1,'missing':2}),SimpleNamespace(reference_relevance={}),SimpleNamespace(reference_relevance={'cat':1})]
    table=RankingTable.from_records(records,samples)
    bank=search_bank([42],12,[.25,.25,.2,.15,.15])
    for _,_,w in bank:
        actual=table.metrics(w)
        expected=[]
        for r,s in zip(records,samples):
            ranked=WeightedSumRanker(RankingWeights(*w)).rank(r['words'],[CriterionScores(*v) for v in r['scores']]);words=[v.word for v in ranked]
            expected.append([precision_at_k(words,s.reference_relevance,5),recall_at_k(words,s.reference_relevance,5),f1_at_k(words,s.reference_relevance,5),ndcg_at_k(words,s.reference_relevance,5),average_precision(words,s.reference_relevance)])
        assert np.allclose(actual,expected,atol=1e-14)
    objectives=table.objectives(bank,[0,1,2])
    assert np.allclose(objectives,[table.metrics(w)[:,3].mean() for _,_,w in bank],atol=1e-14)


def test_visual_baseline_and_weighted_m1_tie_policy_is_explicit():
    records=[{'words':['alpha','zebra'],'scores':[[0,.1,0,0,0],[0,.9,0,0,0]]}]
    table=RankingTable.from_records(records,[SimpleNamespace(reference_relevance={'zebra':1})])
    w=np.array([1,0,0,0,0])
    assert table.orders(w)[0].tolist()==[1,0]
    assert table.orders(w,baseline=True)[0].tolist()==[0,1]
    assert BaselineVisual().rank(['alpha','zebra'],[CriterionScores(*v) for v in records[0]['scores']])[0].word=='alpha'


def test_objective_membership_must_match_tuning_partition(development):
    table=SimpleNamespace(objectives=lambda *_:pytest.fail('must reject before objectives'))
    with pytest.raises(DataLeakageError):fit_training(development,table,development.samples,[0],[])


def test_paired_bootstrap_uses_image_clusters_and_is_deterministic(development):
    values=np.array([[int(s.group_id)/10]*5 for s in development.samples])
    keys,images=image_cluster_means(development.samples,values)
    assert len(keys)==10 and len(images)==10
    assert np.array_equal(clustered_bootstrap(images,42,100),clustered_bootstrap(images,42,100))
    differences=images-images
    assert np.array_equal(clustered_bootstrap(differences,42,100),np.zeros((2,5)))
    with pytest.raises(DataLeakageError):image_cluster_means(development.samples[:-1],values[:-1])


def test_cache_identity_mismatch_rejected(development,tmp_path):
    from dataclasses import asdict
    cefr=tmp_path/'cefr.csv';cefr.write_text('word,cefr\ncat,A2\n');freq=tmp_path/'freq.csv';freq.write_text('word,frequency\ncat,1\n')
    base=ExperimentConfig(cefr,freq);method=V2Config()
    dataset=tmp_path/'dataset_a.json';dataset.write_text('{}');split=tmp_path/'split.json';split.write_text('{}')
    nlp=SimpleNamespace(resource_metadata={});lex=SimpleNamespace(metadata={})
    binding={'development_ids':sorted(s.sample_id for s in development.samples),'selected_groups':sorted({s.group_id for s in development.samples}),'base_config':base.to_dict(),'v2':asdict(method),'dataset_sha256':file_hash(dataset),'split_sha256':file_hash(split),'nlp':{},'wordnet':{},'code_sha256':{},'lexical_resources_sha256':{str(cefr):file_hash(cefr)}}
    verify_binding(binding,development,base,method,dataset,split,nlp,lex)
    for field in ('dataset_sha256','split_sha256','nlp','v2','base_config'):
        invalid={**binding,field:'changed'}
        with pytest.raises(DataLeakageError):verify_binding(invalid,development,base,method,dataset,split,nlp,lex)
    cefr.write_text('changed')
    with pytest.raises(DataLeakageError):verify_binding(binding,development,base,method,dataset,split,nlp,lex)


def test_frozen_candidate_immutable_roundtrip_and_tamper_rejection(tmp_path):
    from dataclasses import asdict
    payload={'phase':'frozen_candidate','method_version':'v2','base':{'weights':RankingWeights().as_dict()},'v2':asdict(V2Config()),'final_holdout_evaluation_authorized':False}
    candidate=FrozenV2Candidate.create(payload);path=tmp_path/'frozen.json';candidate.save(path)
    assert FrozenV2Candidate.load(path)==candidate
    with pytest.raises(FrozenInstanceError):candidate.canonical_json='different'
    changed=candidate.to_dict();changed['base']['weights']['context']=1
    assert candidate.to_dict()==payload
    data=json.loads(path.read_text());data['configuration']['v2']['max_candidates']=10;path.write_text(json.dumps(data))
    with pytest.raises(DataLeakageError):FrozenV2Candidate.load(path)


def test_nested_orchestration_synthetic_and_no_model_loading(development,tmp_path,monkeypatch):
    pytest.importorskip('ijson');pytest.importorskip('matplotlib')
    from dataclasses import asdict
    from vocabulary_ranking.datasets.holdout import plain
    from vocabulary_ranking.v2.tuning import run
    cefr=tmp_path/'cefr.csv';cefr.write_text('word,cefr\ncat,A2\ndog,A2\n')
    freq=tmp_path/'freq.csv';freq.write_text('word,frequency\ncat,1\ndog,2\n')
    base=ExperimentConfig(cefr,freq)
    dataset=tmp_path/'dataset_a.json';dataset.write_text(json.dumps({'metadata':plain(development.dataset.metadata),'samples':[plain(s) for s in development.samples]}))
    split=tmp_path/'split.json';split.write_text(json.dumps({'dataset_name':'Dataset A','development':[s.sample_id for s in development.samples],'internal_test':[]}))
    devconfig=tmp_path/'development.json';devconfig.write_text(json.dumps({'phase':'development','method_version':'v2','dataset_a':str(dataset),'split_manifest':str(split),'base':base.to_dict(),'v2':asdict(V2Config())}))
    config=json.loads(Path('configs/experiment.v2.tuning.json').read_text())
    config.update({'development_config':str(devconfig),'evidence_dir':str(tmp_path/'never_read_model_cache'),'output_dir':str(tmp_path/'output'),'frozen_path':str(tmp_path/'candidate.json'),'optimization_seeds':[42],'trials_per_seed':2,'bootstrap_resamples':20})
    filename=tmp_path/'tuning.json';filename.write_text(json.dumps(config))
    def cached(*args,**kwargs):
        records={}
        for g in sorted({s.group_id for s in development.samples}):
            row={'words':['cat','dog','alpha'],'scores':[[.8,.9,.5,.2,.9],[.2,.8,.1,.4,.8],[.6,.1,1,.1,0]],'sources':[['caption_lexical'],['caption_lexical'],['lexical_expansion']],'v1_context_scores':[.1,.1,0],'expansion_evidence':[[],[],[]]}
            variants={p['name']+'|'+level:row for p in config['parameters'] for level in ('A2','B1','B2')}
            variants.update({'v1_candidates|'+level:row for level in ('A2','B1','B2')})
            records[g]={'caption':'synthetic cat dog','context_counts':dict(scene_labels=1,actions=1,roles=0,attributes=1,related_concepts=2),'context_concepts':3,'variants':variants}
        return records,{'source_method':asdict(V2Config())}
    monkeypatch.setattr('vocabulary_ranking.v2.tuning.reconstruct',cached)
    run(filename)
    result=json.loads((tmp_path/'output/tuning_results.json').read_text())
    assert result['no_neural_inference'] and result['no_heldout_evaluation']
    assert len(result['fold_selections'])==5
    manifest=json.loads((tmp_path/'output/fold_manifest.json').read_text())
    for fold in manifest['folds']:
        assert not set(fold['validation_groups'])&set(fold['training_groups'])
        assert not set(fold['inner_training_groups'])&set(fold['inner_validation_groups'])
    assert not result['freeze_supported'] # strongest baseline ties; no invented superiority
    assert json.loads((tmp_path/'output/selected_candidate.json').read_text())['phase']=='selected_candidate'
    with pytest.raises(FileExistsError):run(filename)
