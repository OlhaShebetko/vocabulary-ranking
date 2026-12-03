"""Final weight-only nested development fitting for fixed v1 candidates/v2 Context.

No architecture search, neural inference or final-test access is implemented.
Final evaluation callers must load FrozenFinalMethod and verify bound resources
before constructing any model or opening a holdout sample.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from importlib.util import find_spec
import json
import platform
from pathlib import Path
import subprocess
import numpy as np

from ..config import RankingWeights
from ..datasets.research import ExperimentConfig
from ..datasets.schema import DataLeakageError,DatasetPartition,Split,require_development
from ..evaluation.checkpoints import atomic_json,digest,file_hash
from .development import load_development,write_csv
from .root_cause import _source_payload_hash
from .tuning import fit_training
from .validation import CRITERIA,METRICS,RankingTable,grouped_folds,search_bank,clustered_bootstrap,image_cluster_means

SEAL='e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115'
ARCHITECTURE={'candidate_generation_version':'v1','context_version':'v2','criteria':list(CRITERIA),'K':5,
              'candidate_generator':'vocabulary_ranking.vocabulary.generator.VocabularyCandidateGenerator',
              'candidate_normalizer':'EnglishLexicalNormalizer / simplemma (unchanged v1)',
              'candidate_context_view':'RuleBasedContextExtractor from same image-derived BLIP caption and YOLO objects (unchanged v1 view)',
              'criterion_context_view':'V2ContextExtractor from same caption/objects; spaCy syntax and pinned WordNet ontology',
              'visual_context_normalizer':'SpacyEnglish (unchanged evaluated v2 scoring)',
              'wordnet_candidate_expansion':False,'new_candidate_sources':False,'normalization_strategy':'identity'}


def validate_architecture(config):
    if config.get('method_version')!='v2' or config.get('candidate_generation_version')!='v1' or config.get('context_version')!='v2' or config.get('criteria')!=list(CRITERIA) or config.get('K')!=5:
        raise DataLeakageError('Fixed v1 candidates/v2 Context/five criteria/K=5 required')
    if config.get('holdout_manifest_sha256')!=SEAL:raise DataLeakageError('Supplied blind seal mismatch; never open holdout to infer it')


@dataclass(frozen=True)
class FrozenFinalMethod:
    """Immutable final method plus separately checked exact JSON-file checksum."""
    canonical_json: str

    @classmethod
    def create(cls,payload):
        validate_architecture(payload)
        if payload.get('phase')!='frozen_final' or payload.get('architecture')!=ARCHITECTURE:raise DataLeakageError('Frozen fixed architecture required')
        if payload.get('holdout_evaluated') is not False or payload.get('holdout_metrics_computed') is not False:raise DataLeakageError('Unevaluated holdout declaration required at freeze')
        base=ExperimentConfig.from_dict(payload['base'])
        if base.k!=5 or base.normalization_strategy!='identity':raise DataLeakageError('Fixed K/normalization required')
        if payload['weights']!=base.weights.as_dict():raise DataLeakageError('Contradictory frozen weights')
        if payload['context_parameters']['max_synsets']!=1:raise DataLeakageError('Context first-sense policy changed')
        if base.context.revision!='82a37760796d32b1411fe092ab5d4e227313294b' or base.semantic.revision!='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268':raise DataLeakageError('Pinned model revision changed')
        return cls(json.dumps(payload,sort_keys=True,allow_nan=False))

    def to_dict(self):return json.loads(self.canonical_json)
    @property
    def configuration_hash(self):return digest(self.to_dict())

    def save(self,path):
        path=Path(path);sidecar=path.with_suffix('.sha256')
        if path.exists() or sidecar.exists():raise FileExistsError('Frozen config/checksum cannot be overwritten')
        atomic_json(path,self.to_dict())
        checksum=file_hash(path)
        atomic_json(sidecar,{'sha256':checksum,'filename':path.name,'canonical_configuration_hash':self.configuration_hash})
        return checksum

    @classmethod
    def load(cls,path):
        path=Path(path);sidecar=path.with_suffix('.sha256')
        if not sidecar.exists():raise DataLeakageError('Frozen checksum missing')
        check=json.loads(sidecar.read_text())
        if check.get('filename')!=path.name or check.get('sha256')!=file_hash(path):raise DataLeakageError('Frozen config modified: file SHA-256 mismatch')
        frozen=cls.create(json.loads(path.read_text()))
        if check.get('canonical_configuration_hash')!=frozen.configuration_hash:raise DataLeakageError('Frozen logical configuration hash mismatch')
        return frozen

    def verify_before_evaluation(self,freeze_record):
        """Fail closed BEFORE holdout I/O/model inference; do not read blind data.

        The future evaluator must separately verify the supplied manifest bytes
        against SEAL when holdout evaluation is explicitly authorized.
        """
        data=self.to_dict();record=json.loads(Path(freeze_record).read_text())
        if record.get('canonical_configuration_hash')!=self.configuration_hash or record.get('final_holdout_manifest_sha256')!=SEAL or record.get('selected_weights')!=data['weights']:
            raise DataLeakageError('Freeze record/configuration mismatch')
        for section in ['implementation_sha256','lexical_resource_sha256','model_files_sha256']:
            for filename,sha in data[section].items():
                if file_hash(filename)!=sha:raise DataLeakageError('Frozen bound resource/source changed: '+filename)
        verify_runtime_resources(data['resource_and_evidence_binding'])
        return self


def best_trial(bank,objectives,seed=None):
    """Primary NDCG only; earlier predeclared trial breaks exact ties."""
    eligible=[i for i,r in enumerate(bank) if seed is None or r[0]==seed]
    if not eligible or len(objectives)!=len(bank) or not np.isfinite(objectives).all():raise ValueError('Invalid search objectives/seed')
    return max(eligible,key=lambda i:float(objectives[i]))


def modal_seed(votes,seeds):
    """No outer metric input: modal INNER-selected seed, earliest seed tie."""
    if not votes or any(seed not in seeds for seed in votes):raise ValueError('Invalid inner votes')
    counts=Counter(votes);return max(seeds,key=lambda s:counts[s])


def verify_runtime_resources(binding):
    """Hash local inference/resources without loading any neural/NLP model."""
    for section in ['lexical_resources_sha256','model_files_sha256']:
        for filename,sha in binding[section].items():
            if file_hash(filename)!=sha:raise DataLeakageError('Cached resource/weights changed: '+filename)
    for relative,sha in binding['baseline_source_hashes'].items():
        if file_hash(Path('src/vocabulary_ranking')/relative)!=sha:raise DataLeakageError('Original evaluated source changed')
    for package,expected in binding['models']['packages'].items():
        if version(package)!=expected:raise DataLeakageError('Inference dependency version drift: '+package)
    nlp=binding['linguistic_resources']['nlp'];spec=find_spec(nlp['model'])
    if spec is None or version(nlp['model'])!=nlp['version']:raise DataLeakageError('Pinned NLP model missing/drifted')
    root=Path(next(iter(spec.submodule_search_locations)))/(nlp['model']+'-'+nlp['version'])
    for filename,sha in nlp['files_sha256'].items():
        if file_hash(root/filename)!=sha:raise DataLeakageError('Pinned NLP resource changed')
    wn=binding['linguistic_resources']['wordnet'];wnroot=Path(binding['source_method']['wordnet_directory'])
    if file_hash(wnroot/'corpora/wordnet.zip')!=wn['sha256']:raise DataLeakageError('Pinned WordNet ontology changed')


def _write_protocol(path,protocol):
    """Predeclare before reading/scoring outcomes; changed resume fails closed."""
    if path.exists() and json.loads(path.read_text())!=protocol:raise DataLeakageError('Predeclared final selection changed')
    atomic_json(path,protocol)


def run(config_path='configs/experiment.v2.final-selection.json'):
    path=Path(config_path).resolve();config=json.loads(path.read_text());validate_architecture(config)
    if config['phase']!='development' or config['neural_inference_allowed'] is not False or config['normalization']!='identity':raise DataLeakageError('Development/cached/identity only')
    if config['outer_folds']!=5 or config['fold_seed']!=42 or config['optimization_seeds']!=[42,43,44,45,46] or config['trials_per_seed']!=128:raise DataLeakageError('Predeclared grouped/search protocol changed')
    output=(path.parent/config['output_dir']).resolve();destination=(path.parent/config['frozen_path']).resolve();prior=(path.parent/config['prior_tuning']).resolve()
    if output.name!='final_freeze' or output.parent.name!='scientific-coco-v2-development' or destination.name!='experiment.v2.final.json' or prior.name!='tuning' or prior.parent!=output.parent:raise DataLeakageError('Protected final output/input scope')
    if (output/'FREEZE_REPORT.md').exists() or destination.exists() or destination.with_suffix('.sha256').exists():raise DataLeakageError('Final configuration already frozen; further tuning forbidden')
    implementation={str(p.resolve()):file_hash(p) for p in [Path(__file__),Path(__file__).with_name('validation.py'),Path(__file__).with_name('tuning.py'),Path(__file__).with_name('root_cause.py')]}
    runtime={'python':platform.python_version(),'packages':{package:version(package) for package in ['numpy','spacy','nltk','simplemma','matplotlib','ijson','torch','transformers','ultralytics']}}
    protocol={**config,'architecture':ARCHITECTURE,'implementation_sha256':dict(implementation),'runtime':runtime,'selection_inputs':'Inner validation NDCG only chooses seed; outer outcomes and secondary metrics never enter selection','freeze_performance_gate':False}
    output.mkdir(parents=True,exist_ok=True);_write_protocol(output/'predeclared_protocol.json',protocol)
    development_path=(path.parent/config['development_config']).resolve();dev=json.loads(development_path.read_text())
    if dev['phase']!='development' or dev['method_version']!='v2':raise DataLeakageError('Original development config required')
    dataset=(development_path.parent/dev['dataset_a']).resolve();split=(development_path.parent/dev['split_manifest']).resolve()
    manifest=json.loads((prior/'fold_manifest.json').read_text());binding=json.loads((prior/'score_cache/binding.json').read_text())
    if file_hash(dataset)!=manifest['dataset_sha256'] or file_hash(split)!=manifest['original_split_sha256']:raise DataLeakageError('Dataset/split changed')
    partition=load_development(dataset,split);require_development(partition);samples=sorted(partition.samples,key=lambda s:(s.group_id,s.target_level.value))
    sample_groups={s.sample_id:s.group_id for s in samples};groups=sorted(set(sample_groups.values()))
    if len(samples)!=12000 or len(groups)!=4000 or sample_groups!=manifest['sample_groups']:raise DataLeakageError('Original 4000 development image groups required')
    folds=grouped_folds(partition,5,42)
    if folds!=[f['validation_groups'] for f in manifest['folds']]:raise DataLeakageError('Existing deterministic fold manifest mismatch')
    for f in manifest['folds']:
        tr=set(f['training_groups']);va=set(f['validation_groups']);it=set(f['inner_training_groups']);iv=set(f['inner_validation_groups'])
        if tr&va or it&iv or it|iv!=tr or tr|va!=set(groups) or len(it)!=2560 or len(iv)!=640:raise DataLeakageError('Nested fold leakage/incomplete partition')
    if len(set(manifest['image_hashes'].values()))!=4000 or any(s.image_sha256!=manifest['image_hashes'][s.group_id] for s in samples):raise DataLeakageError('Image hash grouping mismatch')
    # Read-only integrity proof for the completed cached evidence.
    original=json.loads((prior.parent/'development_evidence/binding.json').read_text())
    if sorted(original['development_ids'])!=sorted(sample_groups) or set(original['selected_groups'])!=set(groups):raise DataLeakageError('Evidence scope mismatch')
    if binding['source_inputs']['dataset_sha256']!=manifest['dataset_sha256'] or binding['source_inputs']['split_sha256']!=manifest['original_split_sha256']:raise DataLeakageError('Evidence input binding mismatch')
    for filename,sha in original['code_sha256'].items():
        if file_hash(filename)!=sha:raise DataLeakageError('Evaluated v2 source changed')
    verify_runtime_resources(binding)
    records={};cache_hashes={};binding_hash=digest(binding)
    for file in sorted((prior/'score_cache').glob('*.json')):
        if file.name=='binding.json':continue
        d=json.loads(file.read_text());payload=d['payload'];g=payload['group_id']
        if g not in groups or g in records or d['binding']!=binding_hash or d['payload_hash']!=digest(payload):raise DataLeakageError('Invalid cached evidence')
        source_hash=_source_payload_hash(prior.parent,g,manifest,binding,original)
        if file.stem!=digest({'group':g,'binding':binding_hash,'source_payload':source_hash}):raise DataLeakageError('Derived/source cache mismatch')
        for level in ['A2','B1','B2']:
            r=payload['variants']['v1_candidates|'+level]
            # v1 pool metadata never has expansion anchors; v2 criteria are shared.
            if any(r['expansion_evidence']):raise DataLeakageError('v1 candidate pool contains expansion evidence')
        records[g]=payload;cache_hashes[file.name]=file_hash(file)
    if set(records)!=set(groups):raise DataLeakageError('Incomplete development evidence')
    input_binding={'original_development_dataset_sha256':manifest['dataset_sha256'],'original_split_sha256':manifest['original_split_sha256'],'fold_manifest_sha256':file_hash(prior/'fold_manifest.json'),
                   'score_binding_hash':binding_hash,'score_cache_file_hashes_digest':digest(cache_hashes),'development_reference_ids_sha256':digest(sorted(sample_groups))}
    _write_protocol(output/'input_binding.json',input_binding);atomic_json(output/'fold_manifest.json',manifest)
    frozen_context_keys=['method_version','nlp_model','nlp_model_version','wordnet_directory','wordnet_revision','wordnet_sha256','max_synsets']
    context_parameters={k:binding['source_method'][k] for k in frozen_context_keys}
    # No expanded pool is constructed or scored.
    table=RankingTable.from_records([records[s.group_id]['variants']['v1_candidates|'+s.target_level.value] for s in samples],samples)
    return _optimize_and_freeze(config,output,destination,partition,samples,groups,manifest,table,binding,input_binding,protocol,implementation,context_parameters)


def _optimize_and_freeze(config,output,destination,partition,samples,groups,manifest,table,binding,input_binding,protocol,implementation,context_parameters):
    bank=search_bank(config['optimization_seeds'],config['trials_per_seed'],[binding['base']['weights'][c] for c in CRITERIA]);search_rows=[];stability=[];inner_rows=[];selection=[];votes=[]
    oof=np.full((len(samples),5),np.nan);predictions={};fitdir=output/'fit_checkpoints';fitdir.mkdir(exist_ok=True)
    def ids(group_ids):
        approved=set(group_ids);return np.array([i for i,s in enumerate(samples) if s.group_id in approved])
    def search(indices,fold,phase):
        training=DatasetPartition(partition.dataset,Split.DEVELOPMENT,tuple(samples[i] for i in indices));require_development(training)
        key={'protocol_hash':digest(protocol),'input_binding':digest(input_binding),'fold':fold,'phase':phase,'sample_ids':[s.sample_id for s in training.samples],'bank':[(seed,kind,list(w)) for seed,kind,w in bank]}
        file=fitdir/(digest(key)+'.json')
        if file.exists():
            doc=json.loads(file.read_text())
            if doc['key']!=json.loads(json.dumps(key)) or doc['scores_hash']!=digest(doc['scores']):raise DataLeakageError('Final search checkpoint mismatch')
            objectives=np.array(doc['scores'])
        else:
            objectives=fit_training(training,table,samples,indices,bank);atomic_json(file,{'key':key,'scores':objectives.tolist(),'scores_hash':digest(objectives.tolist())})
        for j,((seed,kind,w),score) in enumerate(zip(bank,objectives)):
            search_rows.append({'fold':fold,'phase':phase,'seed':seed,'trial':j,'kind':kind,'training_ndcg':float(score),**dict(zip(CRITERIA,w)),'n_training_images':len(indices)//3,'candidate_generation_version':'v1','context_version':'v2'})
        return objectives
    for f in manifest['folds']:
        fold=f['fold'];inner_train=ids(f['inner_training_groups']);inner_val=ids(f['inner_validation_groups']);train=ids(f['training_groups']);validation=ids(f['validation_groups'])
        inner_objectives=search(inner_train,fold,'inner_training');choices=[]
        for seed in config['optimization_seeds']:
            j=best_trial(bank,inner_objectives,seed);metric=float(table.metrics(bank[j][2],inner_val)[:,3].mean());choices.append((metric,seed))
            inner_rows.append({'fold':fold,'seed':seed,'training_trial':j,'inner_training_ndcg':float(inner_objectives[j]),'inner_selection_ndcg':metric,'selection_metric':'NDCG@5'})
        chosen_seed=max(choices,key=lambda x:x[0])[1];votes.append(chosen_seed)
        outer_objectives=search(train,fold,'outer_training_refit')
        for seed in config['optimization_seeds']:
            j=best_trial(bank,outer_objectives,seed);stability.append({'fold':fold,'seed':seed,'selected_seed':seed==chosen_seed,'training_trial':j,'training_ndcg':float(outer_objectives[j]),**dict(zip(CRITERIA,bank[j][2]))})
        j=best_trial(bank,outer_objectives,chosen_seed);weights=bank[j][2];oof[validation]=table.metrics(weights,validation)
        order=table.orders(weights,validation)
        for local,i in enumerate(validation):predictions[i]=[table.words[i][j] for j in order[local] if j<len(table.words[i])][:5]
        selection.append({'fold':fold,'inner_selected_seed':chosen_seed,'outer_training_trial':j,'weights':dict(zip(CRITERIA,weights)),'outer_training_ndcg':float(outer_objectives[j])})
        print(f'Final fixed architecture fold {fold+1}/5: inner-selected seed={chosen_seed}; validation=800 images; inference=0',flush=True)
    if not np.isfinite(oof).all() or (oof<0).any() or (oof>1).any():raise DataLeakageError('Incomplete/bad final OOF metrics')
    selected_seed=modal_seed(votes,config['optimization_seeds']);final_objectives=search(np.arange(len(samples)), 'all_development','final_training_refit');j=best_trial(bank,final_objectives,selected_seed);weights=dict(zip(CRITERIA,bank[j][2]));RankingWeights(**weights)
    write_csv(output/'final_weight_search.csv',search_rows);write_csv(output/'final_weight_stability.csv',stability);write_csv(output/'inner_seed_selection.csv',inner_rows);atomic_json(output/'fold_selections.json',selection)
    final_seed_rows=[]
    for seed in config['optimization_seeds']:
        a=best_trial(bank,final_objectives,seed);final_seed_rows.append({'seed':seed,'selected_final_seed':seed==selected_seed,'training_trial':a,'all_development_training_ndcg':float(final_objectives[a]),**dict(zip(CRITERIA,bank[a][2]))})
    write_csv(output/'all_development_seed_weights.csv',final_seed_rows)
    image_keys,image_values=image_cluster_means(samples,oof)
    if image_keys!=groups:raise DataLeakageError('Image bootstrap clustering mismatch')
    ci=clustered_bootstrap(image_values,config['bootstrap_seed'],config['bootstrap_resamples']);metrics=[];fold_metrics=[]
    for metric_index,metric in enumerate(METRICS):
        fm=[float(oof[ids(f['validation_groups']),metric_index].mean()) for f in manifest['folds']]
        metrics.append({'metric':metric,'K':5,'mean':float(oof[:,metric_index].mean()),'fold_mean':float(np.mean(fm)),'fold_std':float(np.std(fm,ddof=1)),
                        'ci95_low':float(ci[0,metric_index]),'ci95_high':float(ci[1,metric_index]),'n_images':4000,'n_samples':12000,'phase':'development_outer_validation'})
        for fold,value in enumerate(fm):fold_metrics.append({'fold':fold,'metric':metric,'mean':value,'n_images':800,'n_samples':2400,'phase':'development_outer_validation'})
    write_csv(output/'final_development_metrics.csv',metrics);write_csv(output/'fold_metrics.csv',fold_metrics)
    gf={g:f['fold'] for f in manifest['folds'] for g in f['validation_groups']}
    write_csv(output/'per_sample_oof.csv',[{'sample_id':s.sample_id,'group_id':s.group_id,'target_level':s.target_level.value,'fold':gf[s.group_id],**dict(zip(METRICS,oof[i])),'top5':predictions[i],'phase':'development_outer_validation'} for i,s in enumerate(samples)])
    write_csv(output/'per_image_oof.csv',[{'group_id':g,**dict(zip(METRICS,row))} for g,row in zip(groups,image_values)])
    # Previous controls are descriptive only and never enter best_trial/modal_seed.
    import csv
    prior=output.parent/'tuning'
    previous=list(csv.DictReader((prior/'summary.csv').open()));comparison=[]
    strongest=max(CRITERIA,key=lambda m:float(next(r for r in previous if r['method']==m and r['metric']=='ndcg')['mean']))
    for method in dict.fromkeys(['visual',strongest,'proposed','architecture_v1_candidates']):
        for metric in metrics:
            r=next(x for x in previous if x['method']==method and x['metric']==metric['metric'])
            comparison.append({'previous_method':method,'metric':metric['metric'],'previous_development_mean':float(r['mean']),'final_fixed_architecture_oof_mean':metric['mean'],'descriptive_difference':metric['mean']-float(r['mean']),'selection_use':False})
    write_csv(output/'descriptive_comparisons.csv',comparison)
    context_evidence=next(r for r in json.loads((prior/'tuning_results.json').read_text())['paired'] if r['method']=='M4' and r['metric']=='ndcg')
    # Preserve exact implemented source before publishing any immutable config.
    import shutil
    critical=['config.py','criteria/visual.py','criteria/semantic.py','criteria/cefr.py','criteria/educational.py','criteria/contextual.py','cefr/provider.py','lexical/statistics.py','vocabulary/generator.py','vocabulary/normalization.py','context/extraction.py','context/captioning.py','vision/preprocessing.py','vision/detection.py','ranking/ranker.py','ranking/normalization.py','v2/method.py','v2/development.py']
    for relative in critical:
        file=Path('src/vocabulary_ranking')/relative;implementation[str(file.resolve())]=file_hash(file)
    for filename,sha in implementation.items():
        if file_hash(filename)!=sha:raise DataLeakageError('Implementation changed during optimization')
        target=output/'code_snapshots'/Path(filename).relative_to(Path.cwd());target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(filename,target)
    verify_runtime_resources(binding)
    base=ExperimentConfig.from_dict({**binding['base'],'weights':weights})
    lexical_metadata_path=Path('data/lexical_resources.metadata.json')
    lexical_metadata=json.loads(lexical_metadata_path.read_text())
    metadata={'python':protocol['runtime']['python'],'optimization_packages':protocol['runtime']['packages'],'model_runtime':binding['models']}
    payload={'method_version':'v2','phase':'frozen_final',**{k:ARCHITECTURE[k] for k in ['candidate_generation_version','context_version','criteria','K']},'architecture':ARCHITECTURE,
             'weights':weights,'base':base.to_dict(),'context_parameters':context_parameters,'preprocessing_version':binding['preprocessing_version'],
             'model_identities_revisions_hashes':binding['models'],'lexical_resource_sha256':{**binding['lexical_resources_sha256'],str(lexical_metadata_path.resolve()):file_hash(lexical_metadata_path)},'lexical_resource_metadata':lexical_metadata,'model_files_sha256':binding['model_files_sha256'],
             'implementation_sha256':implementation,'resource_and_evidence_binding':binding,'runtime':metadata,'normalization':{'strategy':'identity','fitting_performed':False,'ranges':base.normalization_ranges},
             'evaluation':{'K':5,'target_levels':['A2','B1','B2'],'required_selected_device':'cpu (recorded cached inference device)','metrics':['Precision@5','Recall@5','F1@5','NDCG@5','MAP'],'AP_scope':'full available ranking','bootstrap_cluster':'physical image; all three CEFR variants together','bootstrap_resamples':config['bootstrap_resamples'],'bootstrap_seed':config['bootstrap_seed'],'ties':'final desc, semantic desc, word asc'},
             'random_seeds':{'fold':42,'optimization':config['optimization_seeds'],'selected_optimization_seed':selected_seed},'development_binding':input_binding,
             'weight_selection':{'primary_metric':'NDCG@5','inner':config['inner_selection'],'outer':config['outer_selection'],'final':config['final_selection'],'seed_votes':dict(Counter(votes)),'final_training_ndcg':float(final_objectives[j]),'training_score_is_validation':False},
             'holdout_manifest_sha256':SEAL,'holdout_evaluated':False,'holdout_metrics_computed':False,'holdout_evaluation_executed_in_this_task':False,
             'future_holdout_evaluation_rule':'Only explicit future authorized evaluation of this exact verified frozen configuration; no retuning or method changes based on results; report unfavorable findings.'}
    frozen=FrozenFinalMethod.create(payload)
    checksum=_serialized_sha256(payload)
    git=_git_state()
    record={'frozen_config_path':str(destination),'frozen_config_sha256':checksum,'canonical_configuration_hash':frozen.configuration_hash,'final_holdout_manifest_sha256':SEAL,
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),'git':git,'model_identities_revisions_hashes':binding['models'],'lexical_resource_hashes':binding['lexical_resources_sha256'],
            'development_split_hash':input_binding['original_split_sha256'],'fold_manifest_hash':input_binding['fold_manifest_sha256'],'selected_weights':weights,'primary_selection_metric':'NDCG@5',
            'selection_procedure':payload['weight_selection'],'protocol_hash':digest(protocol),'configuration_fixed_before_weight_search':ARCHITECTURE,
            'final_holdout_evaluated':False,'final_holdout_metrics_exist':False,'sealed_manifest_reopened':False,'original_internal_test_used':False,'sun397_used':False,'neural_inference_calls':0}
    atomic_json(output/'freeze_record.json',record)
    if frozen.save(destination)!=checksum:raise DataLeakageError('Frozen serialization checksum mismatch')
    verified=load_for_final_evaluation(destination,output/'freeze_record.json',checksum)
    if verified!=frozen:raise DataLeakageError('Frozen configuration round-trip changed')
    atomic_json(output/'verification.json',{'development_images':4000,'development_samples':12000,'grouped_folds_no_leakage':True,'all_cefr_variants_grouped':True,'weights_valid':True,'configuration_file_sha256':checksum,'canonical_configuration_hash':frozen.configuration_hash,
              'frozen_config_verification_passed':True,'model_resource_source_hash_verification_passed':True,'no_new_neural_inference':True,'no_architecture_search':True,'no_internal_test_optimization_or_image_access':True,'no_sun_access':True,'no_holdout_access_or_metrics':True,
              'holdout_hash_source':'supplied sealed hash; never reopen blind manifest','final_fit_is_training_only':True})
    _report(output,weights,selection,stability,metrics,comparison,checksum,destination,record,context_evidence)
    print('Final weights frozen:',weights,flush=True);print('Config file SHA-256:',checksum,flush=True)
    return frozen


def _serialized_sha256(payload):
    import hashlib
    return hashlib.sha256((json.dumps(payload,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()


def load_for_final_evaluation(path,freeze_record,expected_sha256):
    """Trusted freeze hash is required; verification happens before holdout I/O."""
    if file_hash(path)!=expected_sha256:raise DataLeakageError('Expected frozen SHA-256 mismatch')
    record=json.loads(Path(freeze_record).read_text())
    if record.get('frozen_config_sha256')!=expected_sha256:raise DataLeakageError('Freeze record file hash mismatch')
    return FrozenFinalMethod.load(path).verify_before_evaluation(freeze_record)


def _git_state():
    def git(*args):
        result=subprocess.run(['git',*args],capture_output=True,text=True,check=False)
        return result.stdout.strip() if result.returncode==0 else None
    return {'commit':git('rev-parse','HEAD'),'dirty':bool(git('status','--porcelain')),'note':'Commit alone does not reproduce uncommitted files; exact executed source snapshots/hashes are archived.'}


def _report(output,weights,selection,stability,metrics,comparison,checksum,destination,record,context_evidence):
    lines=['# FINAL DEVELOPMENT-ONLY weight optimization and freeze','',
           '## A. Fixed architecture','',
           'v1 candidate generation; v2 structured Context; Visual/Semantic/CEFR/Educational/Context; K=5. No expansion/new sources, architecture selection, extraction changes or model inference. The v1 generator receives the unchanged v1 rule-based context view of the same BLIP caption/YOLO detections, exactly as the evaluated architecture control; C_ctx receives v2 Context. Visual/Context scoring uses the unchanged v2 spaCy normalizer. WordNet remains an ontology resource for scene/role extraction, not a candidate expansion engine.','',
           'Five outer grouped folds, seed 42: 3,200 training / 800 validation images (9,600 / 2,400 samples). Inner split 2,560 fitting / 640 selection images. All three CEFR variants and image hashes remain grouped. Original development only: 4,000 images / 12,000 samples.','',
           'Selection was predeclared before scoring: fit the same 680-point bank (seeds 42–46, 128 draws + 8 anchors per seed) on inner training; choose among seed-specific winners by inner NDCG@5, earliest seed exact ties; refit within that chosen seed on outer training, earliest trial exact ties. Final seed is the modal inner-selected seed (earliest seed vote ties); final vector is fitted on all development within that seed. Outer validation and descriptive secondary metrics never select parameters. Full/sparse Dirichlet supports allow zero Context and all other weights. Final full-development training objective is not an independent validation estimate.','',
           'The architecture was selected during earlier exploration on this development partition. These OOF results validate the weight-selection procedure conditional on that already selected architecture; they are not an independent estimate of architecture-selection generalization.','',
           '## B–C. Final weights and stability','',
           '| Criterion | Final weight | Selected-fold SD | Across 25 seed/fold winners: mean ± sample SD | Range |','|---|---:|---:|---|---|']
    for c in CRITERIA:
        winners=np.array([r['weights'][c] for r in selection]);allvals=np.array([r[c] for r in stability])
        lines.append(f'| {c} | {weights[c]:.12f} | {np.std(winners,ddof=1):.9f} | {allvals.mean():.6f} ± {allvals.std(ddof=1):.6f} | [{allvals.min():.6f}, {allvals.max():.6f}] |')
    lines+=['',f'Inner-selected seeds by fold: {[r["inner_selected_seed"] for r in selection]}. Final selected seed: {record["selection_procedure"]["seed_votes"]}. Finite search and identical candidate banks can produce identical winning vectors; this does not prove a continuous global optimum. Seed/fold fits are correlated.','',
            '## D–I. Out-of-fold development metrics','',
            '| Metric | Mean / mean across equal folds | Fold sample SD | Image-cluster 95% CI |','|---|---:|---:|---|']
    for r in metrics:lines.append(f'| {r["metric"]} | {r["mean"]:.9f} | {r["fold_std"]:.9f} | [{r["ci95_low"]:.9f}, {r["ci95_high"]:.9f}] |')
    lines+=['','AP/MAP use the full available candidate ranking; the other metrics use K=5. Bootstrap uses 4,000 physical-image clusters, averaging A2/B1/B2 together, 2,000 resamples, seed 42. Conditional CIs treat fitted models as fixed and do not fully capture overlapping-training or earlier architecture-selection uncertainty. fold_metrics.csv contains every fold mean.','',
            '## J–K. Descriptive controls and Context','',
            '| Previous development control | NDCG@5 | Fixed final architecture OOF minus control |','|---|---:|---:|']
    for r in comparison:
        if r['metric']=='ndcg':lines.append(f'| {r["previous_method"]} | {r["previous_development_mean"]:.9f} | {r["descriptive_difference"]:+.9f} |')
    lines+=['',f'Final Context weight: {weights["context"]:.12f}. No positive/larger weight was forced. Previously supported expanded-pool Context-removal comparison: +{context_evidence["observed_difference"]:.9f} NDCG, 95% CI [{context_evidence["ci95_low"]:.9f}, {context_evidence["ci95_high"]:.9f}]. This evidence belongs to that earlier pool/weights and is not a new removal result for the frozen architecture. Comparisons here are descriptive, not a new architecture selection or a superiority condition for freezing.','',
            '## L–P. Freeze record','',f'- Frozen config: `{destination}`.',f'- Exact config-file SHA-256: `{checksum}`.',f'- Bound blind holdout manifest SHA-256: `{SEAL}`.',f'- Freeze record: `{output/"freeze_record.json"}`.',f'- Git commit: `{record["git"]["commit"]}`; dirty working tree: `{record["git"]["dirty"]}`. Exact source snapshots supplement Git metadata.','',
            'The JSON config is immutable through FrozenFinalMethod; its separate .sha256 JSON record checks exact bytes and canonical configuration. load_for_final_evaluation requires a trusted expected file hash, validates the freeze record and current research source/model/lexical/NLP dependency bindings **before** any holdout sample/model access. Missing sidecars, changed values/bytes/resources or drift fail closed. Plain legacy experiment CLI is not an evaluator for this versioned architecture; a future evaluator must use this loader and the two declared context views.','',
            '## Q–U. Tests and scientific boundary','',
            'Actual test results and additional checkpoint/fold verification are recorded in TEST_RESULTS.md and verification.json. Synthetic tests cover invalid architecture/seal, immutable round-trip/tampering, deterministic selection, development-only objective guards, grouped variants and cache/score invariants.','',
            'No original internal-test images/references/outcomes entered optimization. The original shared Dataset A envelope is traversed by the guarded loader for approved development records; excluded sample records are skipped before reference use/image validation. This is not a claim that the shared source file itself was never read. SUN397 and data/final_holdout_v2 were not opened. No final-holdout metrics were computed; the supplied manifest seal was not reopened.','',
            '**After this freeze, an explicitly authorized future final-holdout evaluation must use exactly this verified method. Its results must never change weights, thresholds, candidates, Context, normalization or models. An unfavorable result must be reported, not tuned away. No holdout evaluation is performed or automatically authorized by this command.**','',
            'No superiority gate is applied: the user fixed the architecture before this weight-only run and requested freeze after successful procedure/integrity checks. Completed/frozen output cannot be overwritten or automatically retuned. Search checkpoints use atomic complete records bound to exact protocol, source/input hashes, training IDs and weight bank.','',
            'Command executed:','',
            '```bash','.venv-v2/bin/python scripts/freeze_v2_final.py --config configs/experiment.v2.final-selection.json','```']
    (output/'FREEZE_REPORT.md').write_text('\n'.join(lines)+'\n')
