"""Synthetic fixed-architecture selection and freeze guards, no real inference."""
from dataclasses import FrozenInstanceError,replace
import copy
import json
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image

from vocabulary_ranking.v2.final_freeze import (ARCHITECTURE,SEAL,FrozenFinalMethod,best_trial,modal_seed,validate_architecture,load_for_final_evaluation,_write_protocol,run)
from vocabulary_ranking.v2.validation import grouped_folds,search_bank
from vocabulary_ranking.v2.tuning import fit_training
from vocabulary_ranking.datasets.research import ExperimentConfig
from vocabulary_ranking.datasets.schema import DatasetMetadata,ExperimentDataset,ExperimentSample,DatasetPartition,Split,DatasetRole,DataLeakageError
from vocabulary_ranking.evaluation.checkpoints import atomic_json,file_hash


def payload():
    base=ExperimentConfig(cefr_lexicon='synthetic_cefr.csv',lexical_statistics='synthetic_frequency.csv').to_dict()
    base['context']['revision']='82a37760796d32b1411fe092ab5d4e227313294b'
    base['semantic']['revision']='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
    return {'method_version':'v2','phase':'frozen_final','candidate_generation_version':'v1','context_version':'v2','criteria':['visual','semantic','cefr','educational','context'],'K':5,
            'architecture':copy.deepcopy(ARCHITECTURE),'holdout_manifest_sha256':SEAL,'holdout_evaluated':False,'holdout_metrics_computed':False,'base':base,'weights':base['weights'],
            'context_parameters':{'max_synsets':1},'implementation_sha256':{},'lexical_resource_sha256':{},'model_files_sha256':{},'resource_and_evidence_binding':{}}


def test_fixed_architecture_expansion_and_seal_guards():
    p=payload();validate_architecture(p);FrozenFinalMethod.create(p)
    for key,value in [('candidate_generation_version','v2'),('context_version','v1'),('criteria',['visual']),('K',10),('holdout_manifest_sha256','wrong')]:
        modified=copy.deepcopy(p);modified[key]=value
        with pytest.raises(DataLeakageError):FrozenFinalMethod.create(modified)
    p['architecture']['wordnet_candidate_expansion']=True
    with pytest.raises(DataLeakageError):FrozenFinalMethod.create(p)


def test_frozen_immutable_roundtrip_and_no_overwrite(tmp_path):
    original=payload();frozen=FrozenFinalMethod.create(original);path=tmp_path/'experiment.v2.final.json';sha=frozen.save(path)
    assert sha==file_hash(path) and FrozenFinalMethod.load(path)==frozen
    assert path.with_suffix('.sha256').exists()
    with pytest.raises(FrozenInstanceError):frozen.canonical_json='changed'
    view=frozen.to_dict();view['weights']['context']=.9
    assert frozen.to_dict()['weights']['context']==.15
    original['base']['context']['revision']='main'
    assert FrozenFinalMethod.load(path)==frozen
    with pytest.raises(FileExistsError):frozen.save(path)


def test_modified_bytes_and_recomputed_sidecar_fail_trusted_freeze(tmp_path,monkeypatch):
    import vocabulary_ranking.v2.final_freeze as module
    p=payload();path=tmp_path/'experiment.v2.final.json';f=FrozenFinalMethod.create(p);sha=f.save(path)
    record=tmp_path/'freeze_record.json';atomic_json(record,{'frozen_config_sha256':sha,'canonical_configuration_hash':f.configuration_hash,'final_holdout_manifest_sha256':SEAL,'selected_weights':p['weights']})
    monkeypatch.setattr(module,'verify_runtime_resources',lambda _:None)
    assert load_for_final_evaluation(path,record,sha)==f
    path.write_text(path.read_text()+' ')
    with pytest.raises(DataLeakageError):FrozenFinalMethod.load(path)
    atomic_json(path.with_suffix('.sha256'),{'sha256':file_hash(path),'filename':path.name,'canonical_configuration_hash':f.configuration_hash})
    with pytest.raises(DataLeakageError,match='Expected frozen'):load_for_final_evaluation(path,record,sha)


def test_changed_bound_resource_blocks_before_evaluation(tmp_path,monkeypatch):
    import vocabulary_ranking.v2.final_freeze as module
    resource=tmp_path/'frequency.csv';resource.write_text('word,frequency\ncup,2\n');p=payload();p['lexical_resource_sha256']={str(resource):file_hash(resource)}
    frozen=FrozenFinalMethod.create(p);path=tmp_path/'experiment.v2.final.json';sha=frozen.save(path);record=tmp_path/'record.json';atomic_json(record,{'frozen_config_sha256':sha,'canonical_configuration_hash':frozen.configuration_hash,'final_holdout_manifest_sha256':SEAL,'selected_weights':p['weights']})
    monkeypatch.setattr(module,'verify_runtime_resources',lambda _:None)
    resource.write_text('word,frequency\ncup,3\n')
    with pytest.raises(DataLeakageError,match='bound resource'):load_for_final_evaluation(path,record,sha)


def test_weight_selection_primary_only_and_seed_vote_ties():
    bank=search_bank([42,43],3,[.25,.25,.2,.15,.15]);scores=np.ones(len(bank))*.4
    assert best_trial(bank,scores)==0
    assert bank[best_trial(bank,scores,43)][0]==43
    assert modal_seed([43,42,43,42],[42,43])==42
    assert modal_seed([43,43,42],[42,43])==43
    assert all((w>=0).all() and np.isclose(w.sum(),1) for _,_,w in bank)
    with pytest.raises(ValueError):best_trial(bank,[float('nan')]*len(bank))


def test_predeclaration_changed_resume_rejected(tmp_path):
    path=tmp_path/'protocol.json';_write_protocol(path,{'seed':42});_write_protocol(path,{'seed':42})
    with pytest.raises(DataLeakageError):_write_protocol(path,{'seed':43})


@pytest.fixture
def development(tmp_path):
    rows=[]
    for i in range(10):
        image=tmp_path/f'{i}.png';Image.new('RGB',(2,3),(i,0,0)).save(image)
        for level in ['A2','B1','B2']:rows.append(ExperimentSample(f'{i}_{level}',image,level,('cup',),{'cup':1},group_id=str(i),image_sha256=file_hash(image)))
    data=ExperimentDataset(DatasetMetadata('A','fixture','development_source','synthetic',30),tuple(rows));return DatasetPartition(data,Split.DEVELOPMENT,data.samples)


def test_development_objective_and_grouping(development):
    folds=grouped_folds(development);assert folds==grouped_folds(development)
    assert all(len(f)==2 for f in folds)
    for f in folds:assert sum(s.group_id in f for s in development.samples)==6
    table=SimpleNamespace(objectives=lambda bank,indices:np.array([.5]))
    assert fit_training(development,table,development.samples,list(range(30)),[(42,'equal',np.ones(5)/5)])[0]==.5


@pytest.mark.parametrize('role,split',[(DatasetRole.DEVELOPMENT_SOURCE,Split.INTERNAL_TEST),(DatasetRole.EXTERNAL_TEST,Split.CROSS_DOMAIN_TEST),(DatasetRole.FINAL_BLIND_HOLDOUT,Split.FINAL_BLIND_HOLDOUT)])
def test_test_data_never_enters_objective(development,role,split):
    data=replace(development.dataset,metadata=replace(development.dataset.metadata,dataset_role=role));bad=DatasetPartition(data,split,data.samples)
    with pytest.raises(DataLeakageError):fit_training(bad,None,None,None,None)
    with pytest.raises(DataLeakageError):grouped_folds(bad)


def test_after_freeze_cannot_retune_before_source_access(tmp_path):
    directory=tmp_path/'configs';directory.mkdir();output=tmp_path/'results/scientific-coco-v2-development/final_freeze';output.mkdir(parents=True)
    config={'method_version':'v2','phase':'development','candidate_generation_version':'v1','context_version':'v2','criteria':['visual','semantic','cefr','educational','context'],'K':5,'holdout_manifest_sha256':SEAL,
            'neural_inference_allowed':False,'normalization':'identity','outer_folds':5,'fold_seed':42,'optimization_seeds':[42,43,44,45,46],'trials_per_seed':128,
            'output_dir':'../results/scientific-coco-v2-development/final_freeze','frozen_path':'experiment.v2.final.json','prior_tuning':'../results/scientific-coco-v2-development/tuning'}
    path=directory/'selection.json';atomic_json(path,config);(directory/'experiment.v2.final.json').write_text('{}')
    with pytest.raises(DataLeakageError,match='already frozen'):run(path)


@pytest.mark.parametrize('installed,allowed',[('1.0',True),('2.0',False)])
def test_all_recorded_runtime_dependencies_checked_without_holdout(monkeypatch,installed,allowed):
    import scripts.verify_v2_final as verifier
    frozen=SimpleNamespace(to_dict=lambda:{'runtime':{'optimization_packages':{'synthetic_pkg':'1.0'}}})
    monkeypatch.setattr(verifier,'load_for_final_evaluation',lambda *args:frozen)
    monkeypatch.setattr(verifier,'version',lambda package:installed)
    if allowed:assert verifier.verify('synthetic_config','synthetic_record','trusted_hash') is frozen
    else:
        with pytest.raises(DataLeakageError,match='version drift'):verifier.verify('synthetic_config','synthetic_record','trusted_hash')
