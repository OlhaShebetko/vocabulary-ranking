"""Synthetic-only confirmatory runner guards; never open the real holdout."""
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from vocabulary_ranking.datasets.schema import DataLeakageError
from vocabulary_ranking.v2.final_evaluation import ImageCheckpoints, comparisons, infer_image, integrity_gate
from vocabulary_ranking.vision.preprocessing import load_image
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.models import SceneContext, CEFRLevel
from vocabulary_ranking.criteria.evaluator import CriterionMatrix


def test_checkpoint_resume_and_drift(tmp_path):
    binding={'config':'frozen','manifest':'sealed'}
    c=ImageCheckpoints(tmp_path/'run',binding)
    c.write('g','objects',[])
    r=ImageCheckpoints(tmp_path/'run',binding,resume=True)
    assert r.read('g','objects')==[]
    with pytest.raises(DataLeakageError):ImageCheckpoints(tmp_path/'run',{'config':'changed'},resume=True)
    with pytest.raises(DataLeakageError):ImageCheckpoints(tmp_path/'run',binding)


def test_checkpoint_tampering_and_partial(tmp_path):
    c=ImageCheckpoints(tmp_path/'run',{'config':'fixed'})
    p=c.path('g','complete');p.parent.mkdir(parents=True)
    p.with_suffix('.partial').write_text('unfinished')
    assert c.read('g','complete') is None
    c.write('g','complete',{'valid':True})
    record=json.loads(p.read_text());record['payload']['valid']=False;p.write_text(json.dumps(record))
    with pytest.raises(DataLeakageError):c.read('g','complete')


def test_frozen_comparisons_zero_weights():
    result=comparisons(dict(zip(('visual','semantic','cefr','educational','context'),(.18,.13,.69,0,0))))
    assert list(result)==['proposed','visual','semantic','cefr','educational','M1','M2','M3','M4','M5']
    assert np.array_equal(result['M3'][0],result['M4'][0])
    assert np.array_equal(result['M4'][0],result['M5'][0])
    for w,b in result.values():assert w.min()>=0 and w.sum()==pytest.approx(1)
    assert result['visual'][1] and not result['M1'][1]


def test_method_gate_before_holdout_access(monkeypatch,tmp_path):
    import vocabulary_ranking.v2.final_evaluation as module
    def reject(*args):raise DataLeakageError('method mismatch')
    monkeypatch.setattr(module,'verify_frozen',reject)
    with pytest.raises(DataLeakageError,match='method mismatch'):
        integrity_gate('bad-config','record',tmp_path/'does-not-exist')


def test_image_interruption_resume_no_repeated_heavy_stages(tmp_path):
    path=tmp_path/'image.png';Image.new('RGB',(5,5),'red').save(path)
    sample=SimpleNamespace(group_id='g',image=path,image_sha256='synthetic')
    calls={'detect':0,'caption':0,'score':0}
    def detect(image):calls['detect']+=1;return []
    def caption(image):calls['caption']+=1;return CaptionResult('a red image','mock','pinned')
    def score(image,objects,context,candidates,target):
        calls['score']+=1
        if calls['score']==2:raise RuntimeError('interrupted')
        return CriterionMatrix((),CEFRLevel(target),path,(),{},normalization_parameters={'strategy':'identity'})
    pipeline=SimpleNamespace(preprocessor=SimpleNamespace(preprocess=load_image),
        detector=SimpleNamespace(detect=detect),context_analyzer=SimpleNamespace(backend=SimpleNamespace(generate=caption)),
        generator=SimpleNamespace(generate=lambda objects,context:[]),scorer=SimpleNamespace(evaluate=score),
        normalizer=SimpleNamespace(transform=lambda x:x))
    extractor=SimpleNamespace(extract=lambda caption,objects:SceneContext(caption=caption.text))
    c=ImageCheckpoints(tmp_path/'run',{'frozen':True})
    with pytest.raises(RuntimeError,match='interrupted'):infer_image(sample,pipeline,extractor,c)
    assert c.read('g','complete') is None
    assert c.read('g','A2') is not None
    restored=ImageCheckpoints(tmp_path/'run',{'frozen':True},resume=True)
    result,reused=infer_image(sample,pipeline,extractor,restored)
    assert not reused and set(result['matrices'])=={'A2','B1','B2'}
    assert calls=={'detect':1,'caption':1,'score':4}
    _,reused=infer_image(sample,pipeline,extractor,restored)
    assert reused and calls=={'detect':1,'caption':1,'score':4}
    # References are never a field of the input object or the inference cache.
    assert 'reference' not in json.dumps(result)


def test_malformed_completed_matrix_rejected(tmp_path):
    from vocabulary_ranking.v2.final_evaluation import validate_completed
    sample=SimpleNamespace(group_id='g',image=tmp_path/'img.png',image_sha256='h')
    with pytest.raises(DataLeakageError):
        validate_completed({'group_id':'wrong','image_sha256':'h','image_path':str(sample.image),'matrices':{}},sample)


def test_existing_complete_run_never_reinferred(tmp_path,monkeypatch):
    import vocabulary_ranking.v2.final_evaluation as module
    monkeypatch.chdir(tmp_path)
    output=Path(module.OUTPUT);output.mkdir(parents=True);(output/'COMPLETE.json').write_text('{}')
    with pytest.raises(DataLeakageError,match='already complete'):module.run(resume=True)


def test_orphaned_resume_rejected(tmp_path):
    with pytest.raises(DataLeakageError,match='Missing checkpoint binding'):
        ImageCheckpoints(tmp_path/'none',{'fixed':True},resume=True)


def test_synthetic_complete_report_reconstructs_all_metrics(tmp_path):
    from vocabulary_ranking.v2.final_evaluation import summarize
    from vocabulary_ranking.datasets.schema import ExperimentSample
    from vocabulary_ranking.criteria.evaluator import CandidateEvaluation
    from vocabulary_ranking.models import VocabularyCandidate, CriterionScores
    from vocabulary_ranking.evaluation.checkpoints import matrix_payload
    config={'weights':dict(zip(('visual','semantic','cefr','educational','context'),(.18,.13,.69,0,0))),
        'criteria':['visual','semantic','cefr','educational','context'],
        'evaluation':{'bootstrap_seed':42,'bootstrap_resamples':10}}
    c=ImageCheckpoints(tmp_path/'run',{'synthetic':True});samples=[]
    for i in range(6):
        path=tmp_path/f'{i}.png';Image.new('RGB',(3,3),(i,0,0)).save(path)
        group=f'g{i}';matrices={}
        for level in ('A2','B1','B2'):
            s=ExperimentSample(f'{group}_{level}',path,level,('cup','drink'),{'cup':3,'drink':1},
                group_id=group,reference_annotations={'objects':[{'label':'cup'}],'human_captions':[{'caption':'drink from a cup'}]})
            samples.append(s);rows=[]
            for word,visual,sem in (('cup',.9,.5),('table',.8,.4)):
                scores=CriterionScores(visual,sem,1,.2,.3)
                rows.append(CandidateEvaluation(VocabularyCandidate(word,('object',)),scores,
                    {'cefr':False,'frequency':False},
                    {'cefr':{'word_level':'B1'},'context':{'sub_scores':{'direct_object':1,'caption':0}}},{},scores))
            matrices[level]=matrix_payload(CriterionMatrix(tuple(rows),CEFRLevel(level),path,(),{}))
        c.write(group,'complete',{'group_id':group,'image_sha256':None,'image_path':str(path),
            'matrices':matrices,'objects':[],'caption':{'text':''}})
    out=tmp_path/'report';out.mkdir();summarize(out,config,samples,c)
    required=('final_metrics.csv','metrics_by_level.csv','baselines.csv','ablations.csv','paired_comparisons.csv',
        'tp_fp_fn.csv','error_examples.csv','error_taxonomy.csv','reference_statistics.csv','candidate_statistics.csv',
        'per_sample_results.csv','FINAL_HOLDOUT_REPORT.md')
    assert all((out/f).exists() for f in required)
    import csv
    metrics=list(csv.DictReader((out/'final_metrics.csv').open()))
    assert next(float(r['mean']) for r in metrics if r['metric']=='precision')==pytest.approx(.2)
    assert next(float(r['mean']) for r in metrics if r['metric']=='recall')==pytest.approx(.5)
    assert len(list((out/'figures').glob('*.png')))==6
