"""Independent references and image-cluster inference on tiny annotations."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
from vocabulary_ranking.datasets.schema import ExperimentSample,ExperimentDataset,DatasetMetadata,DatasetValidationError
from vocabulary_ranking.datasets.ground_truth import AnnotationReferenceBuilder,import_human_judgments
from vocabulary_ranking.evaluation.uncertainty import clustered_intervals
from vocabulary_ranking.evaluation.experiments import _plain


@pytest.fixture
def resources(tmp_path):
    ef=tmp_path/'cefr.csv';sf=tmp_path/'freq.csv'
    ef.write_text('word,cefr\ncup,A2\nred,B1\ndog,B2\nbeach,A2\n')
    sf.write_text('word,frequency\ncup,10\nred,5\ndog,4\nbeach,2\n')
    return ef,sf


@pytest.fixture
def dataset(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(3,2),'red').save(image)
    annotation={'objects':[{'label':'cup'},{'label':'dog'}], 'human_captions':[{'caption':'A red cup'},{'caption':'cups'}]}
    samples=tuple(ExperimentSample('img_'+level,image,level,(),{},group_id='img',annotation_status='pending_expert',reference_annotations=annotation) for level in ('A2','B1','B2'))
    return ExperimentDataset(DatasetMetadata('test','1','development_source','fixture',3),samples)


def test_annotation_formula_normalization_and_legacy_serialization(resources,dataset):
    prepared=AnnotationReferenceBuilder(*resources).references(dataset)
    a2=prepared.samples[0]
    assert dict(a2.reference_relevance)=={'cup':3,'dog':0,'red':.25}
    assert a2.reference_vocabulary==('cup','red')
    assert a2.annotation_status=='ready'
    assert a2.ground_truth['type']=='coco_official_object_and_human_caption_proxy'
    serialized=_plain(a2)
    assert 'reference_vocabulary' in serialized and 'reference_relevance' in serialized
    assert 'expert_ranking' not in serialized and 'relevance' not in serialized
    legacy=replace(a2,expert_ranking=('cup',),relevance={'cup':1})
    assert legacy.reference_vocabulary==('cup',)


def test_reference_cannot_read_predictions_or_import_models(resources,dataset):
    before=AnnotationReferenceBuilder(*resources).references(dataset)
    # Arbitrarily different detector/caption/CLIP prediction records are never arguments.
    predictions={'YOLO':['banana'],'BLIP':'nothing matches','CLIP':[float('nan')]}
    predictions.update(YOLO=['car'],BLIP='a different scene')
    after=AnnotationReferenceBuilder(*resources).references(dataset)
    assert before==after
    # Separate process verifies the reference module loads no ML modules.
    result=subprocess.run([sys.executable,'-c',
        "import sys;import vocabulary_ranking.datasets.ground_truth;assert not any(x in sys.modules for x in ('torch','transformers','ultralytics'))"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    changed=replace(dataset,samples=tuple(replace(s,reference_annotations={'objects':[{'label':'red'}],'human_captions':[{'caption':'red'}]}) for s in dataset.samples))
    assert AnnotationReferenceBuilder(*resources).references(changed).samples[0].reference_relevance!=before.samples[0].reference_relevance


def test_sun_scene_only_claim(resources,dataset):
    sun=replace(dataset,samples=tuple(replace(s,reference_annotations={'scene_category':'/b/beach'}) for s in dataset.samples))
    refs=AnnotationReferenceBuilder(*resources).references(sun)
    assert refs.samples[0].reference_vocabulary==('beach',)
    assert refs.samples[0].ground_truth['claim_scope']=='scene label retrieval only'


def test_human_multiple_annotators_agreement_and_missing_panel(dataset,tmp_path):
    path=tmp_path/'human.csv'
    header='image_id,target_level,candidate_word,relevance_score,annotator_id\n'
    path.write_text(header+'img,A2,cup,3,a\nimg,A2,red,0,a\nimg,A2,cup,3,b\nimg,A2,red,0,b\n')
    prepared,agreement=import_human_judgments(dataset,path)
    assert prepared.samples[0].reference_vocabulary==('cup',)
    assert prepared.samples[1].annotation_status=='pending_expert'
    assert agreement['paired_agreement'][0]['quadratic_weighted_cohen_kappa']==1
    assert prepared.samples[0].ground_truth['annotators']==['a','b']
    path.write_text(header+'img,A2,cup,3,a\nimg,A2,red,0,a\nimg,A2,cup,3,b\n')
    with pytest.raises(DatasetValidationError,match='panel'):import_human_judgments(dataset,path)
    path.write_text(header+'img,A2,cup,3,a\nimg,A2,cup,3,a\n')
    with pytest.raises(DatasetValidationError,match='Duplicate'):import_human_judgments(dataset,path)


def test_clustered_ci_paired_and_deterministic():
    rows=[]
    for image in ('one','two','three'):
        for level in ('A2','B1','B2'):
            for method,score in (('proposed',1),('visual',0)):
                rows.append({'image_id':image,'sample_id':image+level,'ranking_method':method,
                             **{m:score for m in ('precision','recall','f1','ndcg','average_precision')}})
    first=clustered_intervals(rows,resamples=30)
    assert first==clustered_intervals(rows,resamples=30)
    intervals,per_image,paired=first
    assert intervals['proposed']['ndcg']==(1,1)
    assert len(per_image)==6
    assert all(p['n_images']==3 and p['mean_paired_delta']==1 for p in paired)
    # Three image clusters, not nine pseudo-independent CEFR variants.
    assert paired[0]['two_sided_sign_flip_p']==.25


from test_pipeline_integration import pipeline


def test_changed_pipeline_predictions_leave_official_references_unchanged(resources,dataset,pipeline):
    from vocabulary_ranking.models import DetectedObject
    from vocabulary_ranking.context.captioning import CaptionResult
    references=AnnotationReferenceBuilder(*resources).references(dataset)
    image=dataset.samples[0].image
    prediction_before=pipeline.rank_vocabulary(image,'A2',5)
    pipeline.detector.detect.return_value=[DetectedObject('dog',.95,(.1,.1,.8,.8),.49)]
    pipeline.context_analyzer.backend.generate.return_value=CaptionResult('a dog','mock-blip','test')
    pipeline.scorer.semantic.backend.encode_image.return_value=[-1,0]
    pipeline.scorer.semantic.clear_cache()
    prediction_after=pipeline.rank_vocabulary(image,'A2',5)
    assert prediction_before.ranked_words!=prediction_after.ranked_words
    assert AnnotationReferenceBuilder(*resources).references(dataset)==references
