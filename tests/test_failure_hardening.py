"""Runtime-compatible preflight, lossless repair, and interrupted inference recovery."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest
from test_pipeline_integration import pipeline
from test_full_protocol import protocol_config
from test_research_config import factory, config
from test_experiments import data
from vocabulary_ranking.datasets.image_audit import audit_datasets, require_strict_preflight, rank_sample
from vocabulary_ranking.datasets.builders import _image
from vocabulary_ranking.datasets.schema import DatasetValidationError
from vocabulary_ranking.vision.errors import InvalidImageError
from vocabulary_ranking.vision.preprocessing import load_image
from vocabulary_ranking.evaluation.checkpoints import InferenceCheckpoints, CheckpointMismatchError, atomic_json
from vocabulary_ranking.evaluation.protocol import FullExperimentProtocol


def envelope(tmp_path, image):
    path = tmp_path/'dataset.json'
    path.write_text(json.dumps({'metadata':{'dataset_name':'synthetic SUN'}, 'samples':[
        {'sample_id':'s_A2','group_id':'s','target_level':'A2','image':str(image)},
        {'sample_id':'s_B1','group_id':'s','target_level':'B1','image':str(image)}]}))
    return path


def test_decodable_extension_mismatch_builder_and_preflight(tmp_path):
    image = tmp_path/'wrong.jpg'
    Image.new('RGB',(4,4),'red').save(image,format='PNG')
    with pytest.raises(InvalidImageError,match='actual_format=PNG'): load_image(image)
    with pytest.raises(DatasetValidationError,match='actual_format=PNG'): _image(image,tmp_path)
    dataset = envelope(tmp_path,image)
    report = audit_datasets([dataset])
    assert report['datasets'][0]['unique_images']==1
    assert report['datasets'][0]['counts']['extension_mismatch']==1
    assert report['failures'][0]['actual_format']=='PNG'
    assert len(report['failures'][0]['samples'])==2
    with pytest.raises(ValueError,match='Strict image preflight failed'):
        require_strict_preflight([dataset],tmp_path/'report.json')


def test_corrupt_missing_and_good_preflight(tmp_path):
    image=tmp_path/'corrupt.jpg';image.write_bytes(b'not an image')
    dataset=envelope(tmp_path,image)
    assert audit_datasets([dataset])['datasets'][0]['counts']['corrupt']==1
    image.unlink()
    assert audit_datasets([dataset])['datasets'][0]['counts']['missing']==1
    Image.new('RGB',(4,4)).save(image)
    assert require_strict_preflight([dataset])['passed']


def test_failure_reports_sample_context(data):
    sample=data.cross_domain_test.samples[0]
    pipeline=Mock();pipeline.rank_vocabulary.side_effect=InvalidImageError('bad')
    with pytest.raises(InvalidImageError) as caught:
        rank_sample(pipeline,sample,'SUN','cross_domain_test',5)
    detail=caught.value.__notes__[0]
    for item in (sample.sample_id,str(sample.image),'cross_domain_test','actual_format','group_id','target_level'):
        assert item in detail


def test_atomic_completed_sample_survives_interruption(pipeline,tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(5,5),'red').save(image)
    cache=InferenceCheckpoints(tmp_path/'cache',{'config':'one','seed':42})
    original=pipeline.rank_vocabulary
    calls=[]
    def fail_second(path,level,k,**kwargs):
        calls.append(level)
        if level=='B1': raise RuntimeError('interrupted')
        return original(path,level,k,**kwargs)
    pipeline.rank_vocabulary=fail_second
    cache.attach(pipeline)
    first=pipeline.rank_vocabulary(image,'A2',5)
    with pytest.raises(RuntimeError): pipeline.rank_vocabulary(image,'B1',5)
    assert cache.inventory()['completed_matrices']==1
    pipeline.rank_vocabulary=original
    pipeline._inference_checkpoints=None
    resumed=InferenceCheckpoints(tmp_path/'cache',{'config':'one','seed':42},resume=True)
    resumed.attach(pipeline)
    reused=pipeline.rank_vocabulary(image,'A2',5)
    assert reused.criterion_matrix.as_values(normalized=True)==first.criterion_matrix.as_values(normalized=True)
    assert resumed.reused==1 and resumed.computed==0
    pipeline.rank_vocabulary(image,'B1',5)
    assert resumed.computed==1
    assert calls==['A2','B1']
    (tmp_path/'cache'/'unfinished.partial').write_text('{')
    assert resumed.inventory()['completed_matrices']==2


@pytest.mark.parametrize('changed',[{'config':'two','seed':42},{'config':'one','seed':43}])
def test_incompatible_checkpoint_metadata_rejected(tmp_path,changed):
    InferenceCheckpoints(tmp_path,{'config':'one','seed':42})
    with pytest.raises(CheckpointMismatchError): InferenceCheckpoints(tmp_path,changed,resume=True)


def test_corrupted_completed_checkpoint_rejected(pipeline,tmp_path):
    image=tmp_path/'i.png';Image.new('RGB',(4,4)).save(image)
    cache=InferenceCheckpoints(tmp_path/'cache',{'seed':42});cache.attach(pipeline)
    pipeline.rank_vocabulary(image,'A2',5)
    path=next((tmp_path/'cache').glob('*/sample-*.json'))
    data=json.loads(path.read_text());data['matrix']['rows'][0]['raw_scores']['visual']=.123
    atomic_json(path,data)
    with pytest.raises(CheckpointMismatchError): pipeline.rank_vocabulary(image,'A2',5)


def test_frozen_protocol_resume_never_retunes(protocol_config,factory,monkeypatch):
    from vocabulary_ranking.evaluation.experiments import ExperimentRunner
    from vocabulary_ranking.datasets import HyperparameterTuner
    real=ExperimentRunner.run_cross_domain_test
    monkeypatch.setattr(ExperimentRunner,'run_cross_domain_test',lambda *args: (_ for _ in ()).throw(RuntimeError('interrupt')))
    with pytest.raises(RuntimeError,match='interrupt'):
        FullExperimentProtocol(protocol_config,pipeline_factory=factory).run()
    frozen_path=protocol_config.output_dir/'final_config.json'
    before=frozen_path.read_bytes()
    internal=(protocol_config.output_dir/'internal_test/per_sample.csv').read_bytes()
    monkeypatch.setattr(ExperimentRunner,'run_cross_domain_test',real)
    monkeypatch.setattr(HyperparameterTuner,'search',lambda *args: pytest.fail('Retuning after freeze'))
    frozen=FullExperimentProtocol(protocol_config,pipeline_factory=factory).run(resume=True)
    assert frozen_path.read_bytes()==before
    assert (protocol_config.output_dir/'internal_test/per_sample.csv').read_bytes()==internal
    assert (protocol_config.output_dir/'final/report.md').is_file()
    progress=json.loads((protocol_config.output_dir/'checkpoints/progress.json').read_text())
    assert progress['reused_this_invocation']>0
    internal_metadata=json.loads((protocol_config.output_dir/'internal_test/metadata.json').read_text())
    external_metadata=json.loads((protocol_config.output_dir/'cross_domain_test/metadata.json').read_text())
    assert internal_metadata['configuration_hash']==external_metadata['configuration_hash']==frozen.configuration_hash


def test_protocol_resume_rejects_changed_split_or_seed(protocol_config,factory):
    FullExperimentProtocol(protocol_config,pipeline_factory=factory).run()
    changed=replace(protocol_config,random_seed=43)
    with pytest.raises((CheckpointMismatchError,DatasetValidationError)):
        FullExperimentProtocol(changed,pipeline_factory=factory).run(resume=True)

@pytest.mark.parametrize('encoded',['PNG','GIF'])
def test_lossless_local_sun_repair_preserves_references_and_groups(tmp_path,encoded):
    from vocabulary_ranking.datasets.image_repair import repair_sun_images
    from vocabulary_ranking.evaluation.checkpoints import file_hash
    root=tmp_path/'SUN397_subset';folder=root/'a'/'alley';folder.mkdir(parents=True)
    original=folder/'sun_example.jpg'
    Image.new('RGB',(8,8),'red').save(original,format=encoded)
    with Image.open(original) as im: pixels=im.convert('RGB').tobytes()
    (root/'ClassName.txt').write_text('/a/alley\n')
    (root/'subset_manifest.json').write_text(json.dumps({'images':[{'relative_path':'a/alley/sun_example.jpg',
        'sha256':file_hash(original),'scene_category':'/a/alley','size_bytes':original.stat().st_size}]}))
    dataset=tmp_path/'b.json'
    sample={'sample_id':'example_A2','group_id':'example','target_level':'A2','image':str(original),
        'image_sha256':file_hash(original),'scene':'/a/alley','reference_vocabulary':['alley'],'reference_relevance':{'alley':1}}
    dataset.write_text(json.dumps({'metadata':{'dataset_name':'SUN','dataset_role':'external_test'},'samples':[sample]}))
    report=audit_datasets([dataset]);assert not report['passed']
    operations=repair_sun_images(dataset,report,tmp_path/'repair')
    assert audit_datasets([dataset])['passed']
    row=json.loads(dataset.read_text())['samples'][0]
    for field in ('sample_id','group_id','target_level','scene','reference_vocabulary','reference_relevance'):
        assert row[field]==sample[field]
    assert load_image(row['image']).rgb.tobytes()==pixels
    assert Path(operations[0]['backup_path']).is_file()
    assert not original.exists()


def test_checkpoint_rejects_changed_image_bytes(pipeline,tmp_path):
    from vocabulary_ranking.evaluation.checkpoints import file_hash
    image=tmp_path/'i.png';Image.new('RGB',(4,4),'red').save(image)
    cache=InferenceCheckpoints(tmp_path/'cache',{'image_sha256':{str(image):file_hash(image)}})
    cache.attach(pipeline);pipeline.rank_vocabulary(image,'A2',5)
    Image.new('RGB',(4,4),'blue').save(image)
    with pytest.raises(CheckpointMismatchError,match='Image changed'): pipeline.rank_vocabulary(image,'A2',5)
