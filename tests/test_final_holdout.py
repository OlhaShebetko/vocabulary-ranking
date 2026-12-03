"""Blind holdout invariants using synthetic annotations/images; no ML calls."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import pytest
from PIL import Image

from vocabulary_ranking.datasets.holdout import (select_ids,prepare_holdout,verify_holdout,file_sha,validate_source_image,near_duplicates,dhash)
from vocabulary_ranking.datasets import load_dataset,DataLeakageError,DatasetPartition,Split,WeightOptimizer
from vocabulary_ranking.datasets.schema import require_development
from vocabulary_ranking.datasets.splitting import split_dataset_a
from vocabulary_ranking.datasets.tuning import DevelopmentOnlyTuner,fit_normalizer_on_development
from vocabulary_ranking.datasets.research import HyperparameterTuner
from vocabulary_ranking.ranking.normalization import ScoreNormalizer
from vocabulary_ranking.evaluation.ablation import AblationStudyRunner


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    root=tmp_path_factory.mktemp('blind_holdout');train=root/'train2017';train.mkdir();ann=root/'annotations';ann.mkdir()
    images=[];objects=[];captions=[]
    for i in range(2005):
        name=f'{i:012}.png';Image.new('RGB',(3,2),(i//256,i%256,123)).save(train/name)
        images.append({'id':i,'file_name':name,'width':3,'height':2})
        objects.append({'id':i,'image_id':i,'category_id':1 if i%2 else 2,'bbox':[0,0,1,1]})
        captions.append({'id':i,'image_id':i,'caption':'A cup and a dog.'})
    # Corrupt and decodable extension-mismatch exclusions are deterministic.
    (train/'000000000003.png').write_bytes(b'broken')
    images[4]['file_name']='000000000004.jpg';(train/'000000000004.jpg').write_bytes((train/'000000000004.png').read_bytes());(train/'000000000004.png').unlink()
    (ann/'instances_train2017.json').write_text(json.dumps({'images':images,'annotations':objects,'categories':[{'id':1,'name':'cup'},{'id':2,'name':'dog'}]}))
    (ann/'captions_train2017.json').write_text(json.dumps({'images':images,'annotations':captions}))
    a=root/'a.json';b=root/'b.json'
    # Existing images 0/1 excluded; duplicate source image 2 has identical bytes to 5.
    (train/'000000000002.png').write_bytes((train/'000000000005.png').read_bytes())
    for path,i in ((a,0),(b,1)):
        image=train/f'{i:012}.png';path.write_text(json.dumps({'samples':[{'image':str(image),'sample_id':str(i),'group_id':str(i),'image_sha256':file_sha(image)}]}))
    cefr=root/'cefr.csv';cefr.write_text('word,cefr\ncup,A2\ndog,B1\n')
    frequency=root/'frequency.csv';frequency.write_text('word,frequency\ncup,5\ndog,9\n')
    from unittest.mock import patch
    # Constant-color fixtures intentionally collide perceptually; test dHash separately.
    with patch('vocabulary_ranking.datasets.holdout.near_duplicates',return_value=[]):
        metadata=prepare_holdout(train,ann,output_dir=root/'frozen',dataset_a=a,dataset_b=b,
            cefr=cefr,frequency=frequency,workers=2,progress=lambda _:None)
    return root,metadata


def test_default_exact_counts_levels_grouping_and_overlap(frozen):
    root,metadata=frozen;manifest=verify_holdout(root/'frozen')
    data=load_dataset(root/'frozen/final_holdout.json')
    assert len(manifest['images'])==2000 and len(data.samples)==6000
    assert Counter(s.target_level.value for s in data.samples)=={'A2':2000,'B1':2000,'B2':2000}
    assert len({s.image_sha256 for s in data.samples})==2000
    assert len({s.group_id for s in data.samples})==2000
    assert metadata['selected_overlap_dataset_a']==metadata['selected_overlap_dataset_b']==0
    assert len(metadata['invalid_exclusions'])==2
    assert len(metadata['prior_dataset_hash_exclusions'])==2
    assert len(metadata['duplicate_source_exclusions'])==1
    assert metadata['valid_images_available']==2003
    assert {s.ground_truth['version'] for s in data.samples}=={'reference-v1'}
    for level in ('A2','B1','B2'):
        for category in ('cup','dog'):
            refs=[dict(s.reference_relevance) for s in data.samples if s.target_level.value==level and s.category==category]
            assert all(r==refs[0] for r in refs)


def test_selection_seed_order_and_proportional_quotas():
    strata={i:'cup' if i<1500 else 'dog' for i in range(2500)}
    ids,quotas=select_ids(strata)
    assert len(ids)==2000 and quotas=={'cup':1200,'dog':800}
    assert select_ids(dict(reversed(list(strata.items()))))==(ids,quotas)
    assert select_ids(strata,seed=43)[0]!=ids


def test_strict_mismatch_corrupt_missing(tmp_path):
    wrong=tmp_path/'wrong.jpg';Image.new('RGB',(3,2)).save(wrong,format='PNG')
    _,digest,error=validate_source_image((1,wrong,(3,2)))
    assert digest is None and error['actual_format']=='PNG' and error['extension']=='.jpg'
    corrupt=tmp_path/'bad.jpg';corrupt.write_bytes(b'broken')
    assert validate_source_image((2,corrupt,(3,2)))[2]
    assert validate_source_image((3,tmp_path/'missing.jpg',(3,2)))[2]


def test_final_holdout_blocked_from_development_tuning_cv_normalization(frozen,tmp_path):
    root,_=frozen;dataset=load_dataset(root/'frozen/final_holdout.json')
    blind=DatasetPartition(dataset,Split.FINAL_BLIND_HOLDOUT,dataset.samples)
    for split in (Split.DEVELOPMENT,Split.INTERNAL_TEST,Split.CROSS_DOMAIN_TEST):
        with pytest.raises(DataLeakageError):DatasetPartition(dataset,split,dataset.samples)
    with pytest.raises(DataLeakageError):require_development(blind)
    with pytest.raises(DataLeakageError):WeightOptimizer().fit(blind)
    with pytest.raises(DataLeakageError):HyperparameterTuner.search(None,blind,[])
    from vocabulary_ranking.datasets.tuning import WeightSearchConfig
    with pytest.raises(DataLeakageError):WeightOptimizer(config=WeightSearchConfig(cv_folds=3)).optimize(blind,{})
    with pytest.raises(DataLeakageError):DevelopmentOnlyTuner(lambda _:pytest.fail('callback invoked')).fit(blind)
    with pytest.raises(DataLeakageError):fit_normalizer_on_development(ScoreNormalizer(),blind,{})
    with pytest.raises(DataLeakageError):split_dataset_a(dataset,tmp_path/'cv.json')
    # The guard must reject before any runner/config/model access.
    with pytest.raises(DataLeakageError):AblationStudyRunner._guard(None,blind,Split.FINAL_BLIND_HOLDOUT)


def test_manifest_and_artifact_tamper_rejected(frozen,tmp_path):
    import shutil
    root,_=frozen;copy=tmp_path/'copy';shutil.copytree(root/'frozen',copy)
    path=copy/'manifest.json';original=path.read_bytes();path.write_bytes(original+b' ')
    with pytest.raises(DataLeakageError,match='manifest SHA'):verify_holdout(copy,verify_images=False)
    path.write_bytes(original)
    resource=copy/'reference_statistics.json';resource.write_text('{}')
    with pytest.raises(DataLeakageError,match='artifact tampered'):verify_holdout(copy,verify_images=False)


def test_create_once_no_overwrite(frozen):
    root,_=frozen
    with pytest.raises(FileExistsError):prepare_holdout(root/'train2017',root/'annotations',output_dir=root/'frozen')


def test_perceptual_candidates_are_reported_not_excluded(tmp_path):
    a=tmp_path/'a.png';b=tmp_path/'b.png';Image.new('RGB',(9,8),'white').save(a);Image.new('RGB',(9,8),'gray').save(b)
    rows=near_duplicates({1:a},[('v1',b,dhash(b),'v1')])
    assert len(rows)==1 and rows[0]['hamming_distance']==0
    assert 'no automatic exclusion' in rows[0]['status']


def test_reference_construction_independent_and_repeatable(frozen):
    from vocabulary_ranking.datasets.ground_truth import AnnotationReferenceBuilder
    root,_=frozen;dataset=load_dataset(root/'frozen/final_holdout.json')
    result=AnnotationReferenceBuilder(root/'cefr.csv',root/'frequency.csv').references(dataset)
    assert [dict(s.reference_relevance) for s in result.samples]==[dict(s.reference_relevance) for s in dataset.samples]
    assert [s.reference_vocabulary for s in result.samples]==[s.reference_vocabulary for s in dataset.samples]


def test_loader_rejects_role_tampering(frozen,tmp_path):
    import shutil
    root,_=frozen;copy=tmp_path/'holdout';shutil.copytree(root/'frozen',copy)
    path=copy/'final_holdout.json';payload=json.loads(path.read_text());payload['metadata']['dataset_role']='development_source';path.write_text(json.dumps(payload))
    with pytest.raises(DataLeakageError,match='tampered'):load_dataset(path)
