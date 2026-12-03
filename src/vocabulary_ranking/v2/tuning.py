"""Predeclared nested development-only selection, OOF analysis and candidate freeze."""
from collections import Counter,defaultdict
from dataclasses import dataclass,asdict,replace
import csv
import json
from pathlib import Path
import random
import platform
from importlib.metadata import version,PackageNotFoundError
import numpy as np

from ..config import RankingWeights
from ..datasets.research import ExperimentConfig
from ..datasets.schema import DatasetPartition,Split,require_development,DataLeakageError
from ..evaluation.checkpoints import atomic_json,digest,file_hash
from ..evaluation.diagnostics import retrieval_counts
from .development import load_development,write_csv,stats
from .method import V2Config
from .replay import reconstruct
from .validation import CRITERIA,METRICS,RankingTable,grouped_folds,search_bank,clustered_bootstrap,image_cluster_means


@dataclass(frozen=True)
class FrozenV2Candidate:
    """Immutable canonical snapshot; returning a dictionary never exposes state."""
    canonical_json: str

    @classmethod
    def create(cls,payload):
        if payload.get('phase')!='frozen_candidate' or payload.get('method_version')!='v2':raise ValueError('Frozen v2 candidate required')
        RankingWeights(**payload['base']['weights']);V2Config(**payload['v2'])
        return cls(json.dumps(payload,sort_keys=True,allow_nan=False))

    def to_dict(self):return json.loads(self.canonical_json)
    @property
    def configuration_hash(self):return digest(self.to_dict())
    def save(self,path):
        path=Path(path)
        if path.exists():raise FileExistsError('Frozen candidate cannot be overwritten')
        atomic_json(path,{'configuration_hash':self.configuration_hash,'configuration':self.to_dict()})
        checksum=file_hash(path)
        path.with_suffix(path.suffix+'.sha256').write_text(checksum+'  '+path.name+'\n')
        return checksum
    @classmethod
    def load(cls,path):
        path=Path(path);data=json.loads(path.read_text());candidate=cls.create(data['configuration'])
        if candidate.configuration_hash!=data['configuration_hash']:raise DataLeakageError('Frozen configuration hash mismatch')
        sidecar=path.with_suffix(path.suffix+'.sha256')
        if not sidecar.exists() or sidecar.read_text().split()[0]!=file_hash(path):raise DataLeakageError('Frozen file checksum mismatch')
        return candidate


def fit_training(partition,table,samples,indices,bank):
    """Explicit tuning API: exact training membership, role guard before scores."""
    require_development(partition)
    if len(set(indices))!=len(indices) or {samples[i].sample_id for i in indices}!={s.sample_id for s in partition.samples}:
        raise DataLeakageError('Objective indices must equal supplied tuning membership')
    return table.objectives(bank,indices)


def run(configuration_path):
    path=Path(configuration_path);config=json.loads(path.read_text())
    if config.get('phase')!='development' or config.get('method_version')!='v2' or config.get('neural_inference_allowed') is not False:
        raise DataLeakageError('Only cached v2 development tuning is authorized')
    if config['outer_folds']!=5 or not 0<config['inner_validation_fraction']<1 or not config['optimization_seeds']:
        raise ValueError('Five folds and valid inner split/search seeds required')
    output=(path.parent/config['output_dir']).resolve()
    if 'final_holdout' in str(output) or output.is_relative_to(Path('results/scientific-coco-sun-v1').resolve()):raise DataLeakageError('Protected output')
    if (output/'V2_TUNING_REPORT.md').exists():raise FileExistsError('Completed tuning artifacts are preserved')
    frozen_path=(path.parent/config['frozen_path']).resolve()
    if 'final_holdout' in str(frozen_path) or frozen_path.is_relative_to(Path('results/scientific-coco-sun-v1').resolve()):raise DataLeakageError('Protected freeze destination')
    if frozen_path.exists():raise DataLeakageError('Candidate already frozen; no further automatic tuning')
    development_path=(path.parent/config['development_config']).resolve();development=json.loads(development_path.read_text())
    if development.get('phase')!='development' or development['method_version']!='v2':raise DataLeakageError('Original development configuration required')
    dataset=(development_path.parent/development['dataset_a']).resolve();split=(development_path.parent/development['split_manifest']).resolve()
    partition=load_development(dataset,split);require_development(partition)
    samples=sorted(partition.samples,key=lambda s:(s.group_id,s.target_level.value));groups=sorted({s.group_id for s in samples})
    folds=grouped_folds(partition,config['outer_folds'],config['fold_seed'])
    base_data=dict(development['base'])
    for key in ('cefr_lexicon','lexical_statistics'):base_data[key]=str((development_path.parent/base_data[key]).resolve())
    base=ExperimentConfig.from_dict(base_data)
    if config['K']!=5 or base.k!=5 or base.normalization_strategy!='identity':raise ValueError('Predeclared NDCG@5/identity protocol required')
    parameters=config['parameters']
    if len({p['name'] for p in parameters})!=len(parameters):raise ValueError('Duplicate parameters')
    for p in parameters:
        if set(p['values'])!={'max_expansions_per_anchor','include_immediate_hypernym'}:raise ValueError('Only existing bounded expansion parameters are varied')
        V2Config(**{**development['v2'],**p['values']})
    packages={}
    for package in ('numpy','spacy','nltk','simplemma','matplotlib','ijson'):
        try:packages[package]=version(package)
        except PackageNotFoundError:packages[package]='not_installed'
    protocol={**config,'runtime':{'python':platform.python_version(),'packages':packages},'dataset_sha256':file_hash(dataset),'split_sha256':file_hash(split),
              'implementation_sha256':{str(p.resolve()):file_hash(p) for p in (Path(__file__),Path(__file__).with_name('validation.py'),Path(__file__).with_name('replay.py'))}}
    output.mkdir(parents=True,exist_ok=True)
    protocol_path=output/'predeclared_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise DataLeakageError('Predeclared protocol changed')
    atomic_json(protocol_path,protocol) # before any validation outcome calculation
    manifest=[]
    for fold,validation in enumerate(folds):
        training=sorted(set(groups)-set(validation));shuffled=training.copy();random.Random(config['fold_seed']+fold).shuffle(shuffled)
        inner_size=max(1,round(len(training)*config['inner_validation_fraction']))
        inner_validation=sorted(shuffled[:inner_size]);inner_training=sorted(set(training)-set(inner_validation))
        if not inner_training or set(training)&set(validation) or set(inner_training)&set(inner_validation):raise DataLeakageError('Invalid nested image split')
        manifest.append({'fold':fold,'training_groups':training,'validation_groups':validation,'inner_training_groups':inner_training,'inner_validation_groups':inner_validation,
                         'training_samples':3*len(training),'validation_samples':3*len(validation),'inner_training_samples':3*len(inner_training),'inner_validation_samples':3*len(inner_validation)})
    atomic_json(output/'fold_manifest.json',{'phase':'development','seed':config['fold_seed'],'dataset_sha256':file_hash(dataset),'original_split_sha256':file_hash(split),
                 'image_hashes':{s.group_id:s.image_sha256 for s in samples},'sample_groups':{s.sample_id:s.group_id for s in samples},'folds':manifest})
    records,binding=reconstruct(partition,base,development['v2'],dataset,split,(path.parent/config['evidence_dir']).resolve(),output,parameters)
    table_names=[p['name'] for p in parameters]+['v1_candidates']
    tables={name:RankingTable.from_records([records[s.group_id]['variants'][name+'|'+s.target_level.value] for s in samples],samples) for name in table_names}
    old_context={}
    for p in parameters:
        values=[]
        for s in samples:
            r=dict(records[s.group_id]['variants'][p['name']+'|'+s.target_level.value]);r['scores']=[[*row[:4],c] for row,c in zip(r['scores'],r['v1_context_scores'])];values.append(r)
        old_context[p['name']]=RankingTable.from_records(values,samples)
    bank=search_bank(config['optimization_seeds'],config['trials_per_seed'],[base.weights.as_dict()[c] for c in CRITERIA])
    search_rows=[];stability=[];parameter_rows=[];selection=[];oof={};predictions={};selected_records={};votes=Counter()
    def indices(group_ids):
        approved=set(group_ids)
        return np.array([i for i,s in enumerate(samples) if s.group_id in approved],int)
    fit_dir=output/'fit_checkpoints';fit_dir.mkdir(exist_ok=True)
    def search(table,ids,fold,phase,name):
        training=DatasetPartition(partition.dataset,Split.DEVELOPMENT,tuple(samples[i] for i in ids))
        key={'protocol_hash':digest(protocol),'score_binding':digest(binding),'fold':fold,'phase':phase,'parameter':name,'sample_ids':[s.sample_id for s in training.samples],
             'bank':[(seed,kind,list(w)) for seed,kind,w in bank]}
        file=fit_dir/(digest(key)+'.json')
        if file.exists():
            document=json.loads(file.read_text())
            if document['key']!=json.loads(json.dumps(key)) or document['scores_hash']!=digest(document['scores']):raise DataLeakageError('Search checkpoint changed')
            objectives=np.array(document['scores'])
        else:
            objectives=fit_training(training,table,samples,ids,bank)
            atomic_json(file,{'key':key,'scores':objectives.tolist(),'scores_hash':digest(objectives.tolist())})
        for trial,((seed,kind,w),score) in enumerate(zip(bank,objectives)):
            search_rows.append({'fold':fold,'phase':phase,'parameter':name,'seed':seed,'trial':trial,'kind':kind,'training_ndcg':float(score),**dict(zip(CRITERIA,w)),'n_training_images':len(ids)//3,'selection_metric':'NDCG@5'})
        best=int(np.argmax(objectives))
        return bank[best][2],float(objectives[best]),objectives
    methods=('proposed','visual','semantic','cefr','educational','context','M1','M2','M3','M4','architecture_v1_candidates','architecture_v1_context','v2_v1_weights')
    for method in methods:oof[method]=np.full((len(samples),5),np.nan);predictions[method]={}
    for fold,f in enumerate(manifest):
        train=indices(f['training_groups']);validation=indices(f['validation_groups']);inner_train=indices(f['inner_training_groups']);inner_val=indices(f['inner_validation_groups'])
        choices=[]
        for p in parameters:
            name=p['name'];weights,score,_=search(tables[name],inner_train,fold,'inner_training',name)
            metric=float(tables[name].metrics(weights,inner_val)[:,3].mean())
            choices.append((metric,name));parameter_rows.append({'fold':fold,'parameter':name,'inner_training_ndcg':score,'inner_selection_ndcg':metric,'selection_metric':'NDCG@5'})
            print(f'Fold {fold+1}/{len(folds)} parameter={name}; inner primary={metric:.6f}',flush=True)
        name=max(choices,key=lambda pair:pair[0])[1];votes[name]+=1
        weights,score,objectives=search(tables[name],train,fold,'outer_training_refit',name)
        for seed in config['optimization_seeds']:
            options=[j for j,r in enumerate(bank) if r[0]==seed];best=max(options,key=lambda j:objectives[j])
            stability.append({'fold':fold,'seed':seed,'parameter':name,'training_ndcg':float(objectives[best]),**dict(zip(CRITERIA,bank[best][2]))})
        selection.append({'fold':fold,'parameter':name,'weights':dict(zip(CRITERIA,weights)),'training_ndcg':score,'weights_selected_seed':bank[int(np.argmax(objectives))][0]})
        for method in methods:
            table=tables[name];w=weights.copy();baseline=method in CRITERIA
            if baseline:w=np.eye(5)[CRITERIA.index(method)]
            elif method.startswith('M'):
                active=int(method[1:]);w[active:]=0
                # Zero active mass is undefined; equal active weights are a
                # predeclared neutral fallback, not selected on validation.
                w=w/w.sum() if w.sum()>0 else np.array([1/active if j<active else 0 for j in range(5)])
            elif method=='architecture_v1_candidates':table=tables['v1_candidates']
            elif method=='architecture_v1_context':table=old_context[name]
            elif method=='v2_v1_weights':w=np.array([base.weights.as_dict()[c] for c in CRITERIA])
            oof[method][validation]=table.metrics(w,validation,baseline=baseline)
            orders=table.orders(w,validation,baseline=baseline)
            for local,i in enumerate(validation):predictions[method][i]=[table.words[i][j] for j in orders[local] if j<len(table.words[i])]
        for i in validation:selected_records[i]=records[samples[i].group_id]['variants'][name+'|'+samples[i].target_level.value]
        print(f'Fold {fold+1} complete; selected={name}; outer validation images={len(validation)//3}',flush=True)
    if any(not np.isfinite(v).all() for v in oof.values()):raise DataLeakageError('Incomplete OOF predictions')
    write_csv(output/'weight_search.csv',search_rows);write_csv(output/'weight_stability.csv',stability)
    write_csv(output/'parameter_search.csv',parameter_rows);atomic_json(output/'fold_selections.json',selection)
    _outputs(output,config,samples,folds,records,selected_records,oof,predictions,stability,selection,base,binding,protocol,votes,frozen_path,parameters,search,tables,groups)


def _outputs(output,config,samples,folds,records,chosen,oof,predictions,stability,selection,base,binding,protocol,votes,frozen_path,parameters,search,tables,groups):
    per_image={}
    for method,values in oof.items():
        keys,means=image_cluster_means(samples,values)
        if keys!=groups:raise DataLeakageError('Paired cluster membership mismatch')
        per_image[method]=means
    fold_ids=[]
    for f in folds:
        approved=set(f);fold_ids.append(np.array([i for i,s in enumerate(samples) if s.group_id in approved]))
    summaries=[]
    for method,values in oof.items():
        ci=clustered_bootstrap(per_image[method],config['bootstrap_seed'],config['bootstrap_resamples'])
        for j,metric in enumerate(METRICS):
            fm=[values[ids,j].mean() for ids in fold_ids]
            summaries.append({'method':method,'metric':metric,'mean':float(values[:,j].mean()),'fold_mean':float(np.mean(fm)),'fold_std':float(np.std(fm,ddof=1)),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'n_images':len(groups),'n_samples':len(samples),'phase':'development_outer_validation','K':5})
    summary=lambda method:next(r for r in summaries if r['method']==method and r['metric']=='ndcg')
    baselines=list(CRITERIA);ablations=['M1','M2','M3','M4','architecture_v1_candidates','architecture_v1_context']
    strongest_baseline=max(baselines,key=lambda m:summary(m)['mean']);strongest_ablation=max(ablations,key=lambda m:summary(m)['mean'])
    paired=[];family=len(oof)-1
    for method in oof:
        if method=='proposed':continue
        delta=per_image['proposed']-per_image[method]
        ci=clustered_bootstrap(delta,config['bootstrap_seed'],config['bootstrap_resamples'])
        simultaneous=clustered_bootstrap(delta,config['bootstrap_seed'],config['bootstrap_resamples'],alpha=.05/family)
        for j,metric in enumerate(METRICS):
            paired.append({'comparison':'proposed - '+method,'method':method,'metric':metric,'observed_difference':float(delta[:,j].mean()),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'ci_excludes_zero':bool(ci[0,j]>0 or ci[1,j]<0),
                           'simultaneous_ci_low':float(simultaneous[0,j]),'simultaneous_ci_high':float(simultaneous[1,j]),'family':family,'simultaneous_scope':'12 NDCG comparisons; secondary intervals descriptive only','n_image_clusters':len(groups),'strongest_baseline':method==strongest_baseline,'strongest_ablation':method==strongest_ablation})
    write_csv(output/'summary.csv',summaries);write_csv(output/'baselines.csv',[r for r in summaries if r['method'] in baselines]);write_csv(output/'ablation.csv',[r for r in summaries if r['method'] not in baselines]);write_csv(output/'paired_comparisons.csv',paired)
    per_sample=[]
    group_fold={g:f for f,gs in enumerate(folds) for g in gs}
    for method,values in oof.items():
        for i,s in enumerate(samples):per_sample.append({'method':method,'sample_id':s.sample_id,'group_id':s.group_id,'target_level':s.target_level.value,'fold':group_fold[s.group_id],**dict(zip(METRICS,values[i])),'top5':predictions[method][i][:5],'phase':'development_outer_validation'})
    write_csv(output/'per_sample_oof.csv',per_sample)
    write_csv(output/'per_image_oof.csv',[{'method':m,'group_id':g,**dict(zip(METRICS,row))} for m,values in per_image.items() for g,row in zip(groups,values)])
    all_scores=np.concatenate([np.asarray(chosen[i]['scores']) for i in range(len(samples))],axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):correlations=np.corrcoef(all_scores,rowvar=False)
    write_csv(output/'criterion_correlations.csv',[{'criterion_a':a,'criterion_b':b,'pearson':float(correlations[j,k]) if np.isfinite(correlations[j,k]) else None,'n_candidate_level_rows':len(all_scores)} for j,a in enumerate(CRITERIA) for k,b in enumerate(CRITERIA)])
    counts=[];taxonomy=Counter();examples=defaultdict(list);source_events=Counter();source_pos=Counter();source_den=Counter();coverage=[];ctx=[];candidate_counts=[]
    for i,s in enumerate(samples):
        r=chosen[i];words=r['words'];ranking=predictions['proposed'][i];c=retrieval_counts(ranking,s.reference_relevance,words,5)
        counts.append({'sample_id':s.sample_id,'group_id':s.group_id,'target_level':s.target_level.value,**{k:c[k] for k in ('tp','fp','fn','tn_conditional','missing_slots','reference_size','candidate_count')},'universe':'candidate_set union positive_reference_set','phase':'development_outer_validation'})
        coverage.append({'level':s.target_level.value,'positive':c['reference_size'],'covered':c['generated_relevant'],'ceiling':c['oracle_recall_at_k']})
        for word in c['FP']+c['FN']:
            present=word in words;sources=r['sources'][words.index(word)] if present else []
            category=('FN_not_generated' if not present else 'FN_outside_top5') if word in c['FN'] else ('FP_expansion_tagged_unjudged' if 'lexical_expansion' in sources else 'FP_detector_tagged_unjudged' if 'detector' in sources else 'FP_caption_context_unjudged')
            taxonomy[s.target_level.value,category]+=1
            if len(examples[category])<8:examples[category].append({'category':category,'sample_id':s.sample_id,'group_id':s.group_id,'target_level':s.target_level.value,'word':word,'sources':sources,'caption':records[s.group_id]['caption'],'reference_grade':s.reference_relevance.get(word,0),'top5':ranking[:5],'hypothesis_only':category.startswith('FP')})
        for word,sources in zip(words,r['sources']):
            for source in sources:source_den[source]+=1;source_pos[source]+=s.reference_relevance.get(word,0)>0
        if s.target_level.value=='A2':
            candidate_counts.append(len(words));ctx.extend(row[4] for row in r['scores'])
            for sources in r['sources']:
                for source in sources:source_events[source]+=1
    aggregate=[]
    for level in ('ALL','A2','B1','B2'):
        rows=[r for r in counts if level=='ALL' or r['target_level']==level];tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
        p=tp/(tp+fp) if tp+fp else 0;rec=tp/(tp+fn) if tp+fn else 0
        aggregate.append({'target_level':level,'tp':tp,'fp':fp,'fn':fn,'tn_conditional':sum(r['tn_conditional'] for r in rows),'n_samples':len(rows),'micro_precision_retrieved':p,'micro_precision_at5_slots':tp/(5*len(rows)),'micro_recall':rec,'micro_f1_retrieved':2*p*rec/(p+rec) if p+rec else 0,'universe':'candidate_set union positive_reference_set'})
    write_csv(output/'tp_fp_fn.csv',aggregate);write_csv(output/'per_sample_tp_fp_fn.csv',counts)
    write_csv(output/'error_taxonomy.csv',[{'target_level':l,'category':c,'events':n,'classification':'reference-relative; not expert-validated error cause'} for (l,c),n in sorted(taxonomy.items())])
    write_csv(output/'error_examples.csv',[row for rows in examples.values() for row in rows])
    candidate_statistics=[]
    for level in ('ALL','A2','B1','B2'):
        rows=[r for r in coverage if level=='ALL' or r['level']==level];total=sum(r['positive'] for r in rows);covered=sum(r['covered'] for r in rows)
        candidate_statistics.append({'target_level':level,'positive_references':total,'covered':covered,'absent':total-covered,'micro_coverage':covered/total if total else 0,'macro_ceiling_recall5':float(np.mean([r['ceiling'] for r in rows])),
            'candidate_distribution':dict(sorted(Counter(candidate_counts).items())),'candidate_count':stats(candidate_counts),'zero_image_fraction':sum(c==0 for c in candidate_counts)/len(groups)})
    write_csv(output/'candidate_statistics.csv',candidate_statistics)
    write_csv(output/'candidate_provenance.csv',[{'source':s,'candidate_events_physical':n,'membership_fraction':n/sum(candidate_counts),'positive_reference_memberships':source_pos[s],'candidate_level_memberships':source_den[s],'unjudged_fraction':1-source_pos[s]/source_den[s]} for s,n in sorted(source_events.items())])
    fields=('scene_labels','actions','roles','attributes','related_concepts')
    context_summary={'context_score_distribution':stats(ctx),'context_concepts':stats([records[g]['context_concepts'] for g in groups]),'all_structured_empty_fraction':float(np.mean([all(records[g]['context_counts'][f]==0 for f in fields[:4]) for g in groups])),
                     **{f+'_nonempty_fraction':float(np.mean([records[g]['context_counts'][f]>0 for g in groups])) for f in fields}}
    write_csv(output/'context_statistics.csv',[context_summary])
    final_parameter=max(parameters,key=lambda p:votes[p['name']])
    weights,training_score,objectives=search(tables[final_parameter['name']],np.arange(len(samples)),'full_development','final_fit',final_parameter['name'])
    # Persist final refit trials as TRAINING scores, never label them CV results.
    final_rows=[{'seed':seed,'trial':j,'kind':kind,'training_ndcg':float(objectives[j]),**dict(zip(CRITERIA,w))} for j,(seed,kind,w) in enumerate(search_bank(config['optimization_seeds'],config['trials_per_seed'],[base.weights.as_dict()[c] for c in CRITERIA]))]
    write_csv(output/'final_refit_weight_search.csv',final_rows)
    write_csv(output/'final_refit_seed_weights.csv',[max((r for r in final_rows if r['seed']==seed),key=lambda r:r['training_ndcg']) for seed in config['optimization_seeds']])
    paired_ndcg=lambda method:next(r for r in paired if r['method']==method and r['metric']=='ndcg')
    supported=votes[final_parameter['name']]>=3 and paired_ndcg(strongest_baseline)['simultaneous_ci_low']>0 and paired_ndcg(strongest_ablation)['simultaneous_ci_high']>=0
    frozen_checksum=frozen_hash=None
    selected_base=replace(base,weights=RankingWeights(*weights));selected_method={**binding['source_method'],**final_parameter['values']}
    payload={'method_version':'v2','phase':'frozen_candidate' if supported else 'selected_candidate','freeze_supported':bool(supported),
             'final_holdout_evaluation_authorized':False,'base':selected_base.to_dict(),'v2':selected_method,'K':5,
             'runtime':protocol['runtime'],'fold_manifest_sha256':file_hash(output/'fold_manifest.json'),
             'development_selection':{'protocol_hash':digest(protocol),'parameter_votes':dict(votes),'parameter':final_parameter['name'],'training_only_ndcg':training_score,'outer_folds':5,'fold_seed':config['fold_seed'],'optimization_seeds':config['optimization_seeds']},
             'resource_and_evidence_binding':binding,'dataset_name':'MS COCO 2017 validation / original development only','blind_holdout_seal_supplied_by_user':'e9d3b3041497e77456eae424f0774c79ccaaa7848df65bacb4bf9f2415e14115'}
    atomic_json(output/'selected_candidate.json',payload)
    if supported:
        candidate=FrozenV2Candidate.create(payload);frozen_checksum=candidate.save(frozen_path);frozen_hash=candidate.configuration_hash
        assert FrozenV2Candidate.load(frozen_path)==candidate
    result={'phase':'development_outer_validation','summary':summaries,'paired':paired,'fold_selections':selection,'parameter_votes':dict(votes),'selected_parameter':final_parameter,'final_weights':dict(zip(CRITERIA,weights)),
            'final_training_ndcg':training_score,'strongest_baseline':strongest_baseline,'strongest_ablation':strongest_ablation,'freeze_supported':bool(supported),'frozen_path':str(frozen_path) if supported else None,'frozen_file_sha256':frozen_checksum,'frozen_configuration_hash':frozen_hash,
            'context':context_summary,'candidate_statistics':candidate_statistics,'aggregate_errors':aggregate,'no_neural_inference':True,'no_heldout_evaluation':True,'weight_stability':stability,'protocol_hash':digest(protocol)}
    atomic_json(output/'tuning_results.json',result)
    _figures(output,result,correlations)
    _report(output,result,config)


def _figures(output,result,correlations):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=output/'figures';directory.mkdir(exist_ok=True)
    rows=[r for r in result['summary'] if r['metric']=='ndcg' and r['method'] not in CRITERIA]
    fig,ax=plt.subplots(figsize=(11,5));ax.bar([r['method'] for r in rows],[r['mean'] for r in rows],yerr=[r['fold_std'] for r in rows]);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('Outer-validation NDCG@5 (fold SD)');fig.tight_layout();fig.savefig(directory/'ablation_ndcg.png');plt.close(fig)
    fig,ax=plt.subplots();ax.boxplot([[r[c] for r in result['weight_stability']] for c in CRITERIA],tick_labels=CRITERIA);ax.set_ylabel('Training-selected weight, 5 folds × 5 seeds');fig.tight_layout();fig.savefig(directory/'weight_stability.png');plt.close(fig)
    fig,ax=plt.subplots();im=ax.imshow(correlations,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(5),CRITERIA,rotation=30);ax.set_yticks(range(5),CRITERIA);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(directory/'criterion_correlation_matrix.png');plt.close(fig)
    allrow=result['aggregate_errors'][0];matrix=np.array([[allrow['tp'],allrow['fn']],[allrow['fp'],allrow['tn_conditional']]])
    fig,ax=plt.subplots();ax.imshow(matrix,cmap='Blues');ax.set_xticks([0,1],['Retrieved','Not retrieved']);ax.set_yticks([0,1],['Reference positive','Other in C ∪ R']);ax.set_title('Reference-relative counts; TN conditional on C ∪ R')
    for (j,k),value in np.ndenumerate(matrix):ax.text(k,j,f'{value:,}',ha='center')
    fig.tight_layout();fig.savefig(directory/'confusion_matrix.png');plt.close(fig)
    fig,ax=plt.subplots();rows=result['aggregate_errors'][1:];positions=np.arange(3)
    for j,key in enumerate(('tp','fp','fn')):ax.bar(positions+(j-1)*.25,[r[key] for r in rows],width=.25,label=key.upper())
    ax.set_xticks(positions,['A2','B1','B2']);ax.legend();ax.set_ylabel('Reference-relative events');fig.tight_layout();fig.savefig(directory/'tp_fp_fn_by_level.png');plt.close(fig)


def _report(output,result,config):
    rows={r['method']:{m:next(x for x in result['summary'] if x['method']==r['method'] and x['metric']==m) for m in METRICS} for r in result['summary']}
    lines=['# v2 DEVELOPMENT-ONLY nested validation','',
           'Five grouped outer folds, seed 42: each 3,200 tuning / 800 validation images (9,600 / 2,400 samples). Each outer training partition contains an inner 2,560 / 640 image split for weight fitting / parameter selection. All CEFR variants and SHA-256 image groups remain together. No neural inference was repeated. The protocol/grid was written before outcome calculation.', '',
           'Primary selection metric is NDCG@5 only. Five optimization seeds use 128 stochastic trials each plus equal/expert/v1/vertex anchors; full and sparse symmetric Dirichlet supports permit exact zero weights. Outer outcomes select neither parameters nor seeds. Final parameter uses inner-selection votes; final weight fitting uses all development and its training score is not reported as validation performance.', '',
           '| Method | P@5 | R@5 | F1@5 | NDCG@5 | MAP (full available ranking) | NDCG fold SD |','|---|---:|---:|---:|---:|---:|---:|']
    for method,metrics in rows.items():lines.append('| '+method+' | '+' | '.join(f"{metrics[m]['mean']:.6f}" for m in METRICS)+f" | {metrics['ndcg']['fold_std']:.6f} |")
    lines+=['',f"Selected parameter: {result['selected_parameter']}; inner votes: {result['parameter_votes']}.",f"Final full-development training-selected weights: {result['final_weights']}.",
            '', 'Nested M1–M4 zero disabled criteria and renormalize the selected Proposed weights; they are not independently retuned optima. If active mass is zero, equal active weights are the fixed fallback. Pure baselines rank by their own criterion then alphabetically. Weighted M1 has the same R=C_vis but uses Semantic in exact ties, per the existing WeightedSumRanker. Thus M1 is not a semantic-free tie policy; Visual baseline provides that control. Context-only is an evidence-grounding diagnostic, not validated educational effectiveness.', '',
            'Architecture ablations hold the selected fold weights fixed: v1_candidates changes only the candidate set; v1_context retains v2 candidates/all other scores and restores the entire v1 Context extractor/matcher. v2_v1_weights changes only aggregation weights. These comparisons isolate the specified intervention under each fold-selected model, not an additive causal decomposition or a claim about independently optimized ablations.', '',
            f"Strongest pure baseline: {result['strongest_baseline']}; strongest ablation: {result['strongest_ablation']} (descriptive outer-validation comparison only).", '',
            '| Proposed minus comparator | NDCG difference | Image-cluster 95% CI | Simultaneous CI (12 NDCG comparisons) |','|---|---:|---|---|']
    for r in result['paired']:
        if r['metric']=='ndcg':lines.append(f"| {r['method']} | {r['observed_difference']:.6f} | [{r['ci95_low']:.6f}, {r['ci95_high']:.6f}] | [{r['simultaneous_ci_low']:.6f}, {r['simultaneous_ci_high']:.6f}] |")
    lines+=['', 'Bootstrap resamples physical images and keeps A2/B1/B2 together. Ordinary 95% intervals are descriptive; the predeclared freeze rule uses Bonferroni simultaneous NDCG intervals to account for choosing the strongest comparator. Secondary metrics do not select parameters. Conditional bootstrap treats the fitted cross-validation models as fixed; overlapping fold training and model-selection uncertainty are not fully captured.', '',
            f"Freeze supported by the predeclared rule: {result['freeze_supported']}. Frozen path: {result['frozen_path']}. File SHA-256: {result['frozen_file_sha256']}. Canonical configuration hash: {result['frozen_configuration_hash']}.", '',
            f"Context diagnostics: {result['context']}.", '',
            'FP means retrieved but not positive in independent reference labels, not a human-validated incorrect word. FN_not_generated is a coverage failure; FN_outside_top5 is a ranking/cutoff failure. Expansion-tagged FP is provenance membership, not proof that WordNet caused an error. Representative examples are deterministic illustrations, never inputs to a dictionary edit. TN exists only within each candidate ∪ positive-reference universe. Macro metrics and micro counts are separate files.', '',
            'Limits: first-sense/generic WordNet expansions, non-exhaustive references, CEFR annotation omissions, sparse explicit roles, caption hallucination and normalization ambiguity remain. No successful future holdout experiment, educational improvement, or statistical superiority is claimed unless the reported interval supports that comparison. A frozen candidate is not authorization to evaluate the final holdout.', '',
            'Original COCO internal test, SUN397 and final_holdout_v2 were not used for selection or evaluation. No held-out outcomes/cache was scanned; the blind seal was not reopened. All v1 and previous v2-development artifacts remain preserved.', '',
            'Machine-readable details: predeclared_protocol.json; fold_manifest.json; weight_search.csv; weight_stability.csv; parameter_search.csv; fold_selections.json; summary.csv; ablation.csv; baselines.csv; paired_comparisons.csv; criterion_correlations.csv; candidate_statistics.csv; candidate_provenance.csv; context_statistics.csv; tp_fp_fn.csv; error_taxonomy.csv; error_examples.csv; per_sample_oof.csv; per_image_oof.csv; tuning_results.json. Figures are under figures/.']
    (output/'V2_TUNING_REPORT.md').write_text('\n'.join(lines)+'\n')
