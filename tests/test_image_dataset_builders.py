"""Tiny official-schema fixtures; unique pixel content except explicit leakage tests."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from PIL import Image
import pytest

from vocabulary_ranking.datasets.builders import prepare_image_datasets
from vocabulary_ranking.datasets import load_dataset, prepare_experiment_data, DataLeakageError, DatasetValidationError, WeightOptimizer
from vocabulary_ranking.datasets.splitting import split_dataset_a
from vocabulary_ranking.datasets.schema import require_development, validate_independent_datasets


@pytest.fixture
def raw(tmp_path):
    coco, annotations, sun = tmp_path/'val2017', tmp_path/'annotations', tmp_path/'SUN397'
    for directory in (coco, annotations, sun): directory.mkdir()
    images, objects, captions = [], [], []
    for i in range(10):
        name = f'{i:012}.png'
        Image.new('RGB', (4, 3), (i*15, 1, 2)).save(coco/name)
        images.append({'id':i, 'file_name':name, 'width':4, 'height':3})
        objects.append({'id':i,'image_id':i,'category_id':1 if i<5 else 2,'bbox':[0,0,2,2], 'area':4})
        captions.append({'id':i,'image_id':i,'caption':'A human caption.'})
    (annotations/'instances_val2017.json').write_text(json.dumps({'images':images,'categories':[{'id':1,'name':'cup'},{'id':2,'name':'dog'}],'annotations':objects}))
    (annotations/'captions_val2017.json').write_text(json.dumps({'images':images,'annotations':captions}))
    (sun/'ClassName.txt').write_text('/a/abbey\n/b/beach\n/c/cafe\n')
    for index,name in enumerate(('a/abbey','b/beach','c/cafe')):
        directory = sun/name; directory.mkdir(parents=True)
        for j in range(3): Image.new('RGB',(4,3),(index*30+j,150,100)).save(directory/f'{j}.jpg')
    return coco, annotations, sun


def build(raw, output, seed=42):
    # Synthetic lexical inputs: the test must not read private data/*.csv.
    resources = Path(__file__).parent / 'fixtures'
    return prepare_image_datasets(*raw, output_dir=output, seed=seed,
        expected_coco_images=10, sun_categories=2, sun_per_category=2,
        cefr_lexicon=resources/'image_builder_cefr.csv',
        lexical_statistics=resources/'image_builder_frequency.csv')


def test_image_level_split_then_expansion_determinism_and_compatible_loading(raw, tmp_path):
    output = tmp_path/'data'
    report = build(raw, output)
    assert report['dataset_a']['unique_images'] == 10
    assert report['dataset_a']['samples'] == 30
    assert report['dataset_a']['samples_per_target_level'] == {'A2':10,'B1':10,'B2':10}
    assert report['development'] == {'unique_images':8,'samples':24}
    assert report['internal_test'] == {'unique_images':2,'samples':6}
    assert report['dataset_b']['unique_images'] == 4
    assert report['dataset_b']['samples'] == 12
    assert not report['cross_dataset_overlap'] and not report['missing_corrupt_files']
    a,b = load_dataset(output/'dataset_a.json'),load_dataset(output/'dataset_b.json')
    prepared = prepare_experiment_data(a,b,output/'splits/dataset_a_split.json')
    dev,test = prepared.dataset_a.development,prepared.dataset_a.internal_test
    assert {s.image for s in dev.samples}.isdisjoint({s.image for s in test.samples})
    assert {s.image_sha256 for s in dev.samples}.isdisjoint({s.image_sha256 for s in test.samples})
    for group in {s.group_id for s in a.samples}:
        variants = [s for s in a.samples if s.group_id==group]
        assert {s.target_level.value for s in variants} == {'A2','B1','B2'}
        assert all(s in dev.samples for s in variants) or all(s in test.samples for s in variants)
        assert variants[0].reference_annotations['human_captions'][0]['caption']=='A human caption.'
    assert prepared.cross_domain_test.dataset.metadata.dataset_role.value=='external_test'
    with pytest.raises(DataLeakageError): WeightOptimizer().fit(prepared.cross_domain_test)
    assert require_development(dev) is dev
    assert all(s.ground_truth['type']=='coco_official_object_and_human_caption_proxy' for s in dev.samples)
    original = (output/'splits/dataset_a_split.json').read_bytes()
    assert build(raw, output) == report
    assert (output/'splits/dataset_a_split.json').read_bytes()==original
    with pytest.raises(DatasetValidationError): build(raw, output,seed=43)


def test_manifest_cannot_separate_level_variants(raw,tmp_path):
    output=tmp_path/'data';build(raw,output)
    a=load_dataset(output/'dataset_a.json');path=output/'splits/dataset_a_split.json'
    manifest=json.loads(path.read_text())
    manifest['development'][0],manifest['internal_test'][0] = manifest['internal_test'][0],manifest['development'][0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(DataLeakageError,match='variants'): split_dataset_a(a,path)


def test_cross_dataset_sha_overlap_different_ids_fails(raw,tmp_path):
    coco,ann,sun=raw
    # Cover all eligible SUN files so chosen categories cannot evade overlap.
    for path in list(sun.rglob('*.jpg')):
        path.with_suffix('.png').write_bytes(next(coco.glob('*.png')).read_bytes())
        path.unlink()
    with pytest.raises(DataLeakageError):build(raw,tmp_path/'data')
    assert not (tmp_path/'data/dataset_a.json').exists()


def test_duplicate_coco_hash_and_corrupt_missing_images(raw,tmp_path):
    coco,ann,sun=raw
    files=sorted(coco.glob('*.png'));original=files[1].read_bytes()
    files[1].write_bytes(files[0].read_bytes())
    with pytest.raises(DataLeakageError,match='Duplicate'):build(raw,tmp_path/'duplicates')
    files[1].write_bytes(original);files[0].write_bytes(b'corrupt')
    with pytest.raises(DatasetValidationError,match='Corrupt'):build(raw,tmp_path/'corrupt')
    stats=json.loads((tmp_path/'corrupt/dataset_statistics.json').read_text())
    assert stats['missing_corrupt_files']
    files[0].unlink()
    with pytest.raises(DatasetValidationError,match='Missing'):build(raw,tmp_path/'missing')


def test_wrong_coco_size_missing_caption_and_tampered_image_sha(raw,tmp_path):
    with pytest.raises(DatasetValidationError,match='Expected'):prepare_image_datasets(*raw,output_dir=tmp_path/'wrong',sun_categories=2,sun_per_category=2)
    output=tmp_path/'data';build(raw,output)
    next(raw[0].glob('*.png')).write_bytes(b'changed')
    with pytest.raises(DataLeakageError,match='SHA-256'):load_dataset(output/'dataset_a.json')


def test_sha_overlap_guard_not_only_builder(raw,tmp_path):
    output=tmp_path/'data';build(raw,output)
    a,b=load_dataset(output/'dataset_a.json'),load_dataset(output/'dataset_b.json')
    sample=replace(b.samples[0], image=a.samples[0].image,image_sha256=a.samples[0].image_sha256)
    b=replace(b,samples=(sample,*b.samples[1:]))
    with pytest.raises(DataLeakageError,match='SHA-256'):validate_independent_datasets(a,b)


def test_development_cv_keeps_all_image_variants_together(raw,tmp_path):
    from vocabulary_ranking.criteria.evaluator import CandidateEvaluation, CriterionMatrix
    from vocabulary_ranking.datasets import WeightSearchConfig
    from vocabulary_ranking.models import VocabularyCandidate, CriterionScores
    output=tmp_path/'data';build(raw,output)
    a=load_dataset(output/'dataset_a.json')
    a=replace(a,samples=tuple(replace(s,annotation_status='ready') for s in a.samples))
    development=split_dataset_a(a,tmp_path/'ready_split.json').development
    seen=[]
    def builder(training,validation):
        train_groups={s.group_id for s in training.samples}
        valid_groups={s.group_id for s in validation.samples}
        assert train_groups.isdisjoint(valid_groups)
        assert all(sum(s.group_id==g for s in validation.samples)==3 for g in valid_groups)
        seen.append(valid_groups)
        score=CriterionScores(1,1,1,1,1)
        row=CandidateEvaluation(VocabularyCandidate('cup'),score,{},None,{},score)
        return {s.sample_id:CriterionMatrix((row,),s.target_level,s.image,(),{}) for s in validation.samples}
    WeightOptimizer(config=WeightSearchConfig(number_of_trials=1,cv_folds=2),output_dir=tmp_path/'tuning').fit(development,fold_matrix_builder=builder)
    assert len(seen)==2 and set.union(*seen)=={s.group_id for s in development.samples}
