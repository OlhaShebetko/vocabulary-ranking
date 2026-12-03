"""Development-only evidence comparison. Never read held-out result files.

Only the Dataset A envelope/split membership are parsed. Internal sample records
are dropped before reference access or image hashing/validation. The gate binds
paths and target levels to approved development IDs before any inference/cache I/O.
"""
from collections import Counter,defaultdict
from dataclasses import asdict,replace
from pathlib import Path
import csv
import json
import random
from math import isfinite

from ..datasets.schema import (DatasetMetadata,ExperimentDataset,ExperimentSample,DatasetPartition,
    DatasetRole,Split,DataLeakageError,require_development)
from ..datasets.research import ExperimentConfig
from ..models import DetectedObject,VocabularyCandidate
from ..context.captioning import CaptionResult
from ..context.extraction import RuleBasedContextExtractor
from ..vocabulary.generator import VocabularyCandidateGenerator
from ..criteria.visual import VisualRelevanceScorer
from ..criteria.contextual import ContextualSuitabilityScorer
from ..evaluation.checkpoints import atomic_json,digest,file_hash
from ..vision.preprocessing import load_image
from .method import V2Config,SpacyEnglish,WordNetLexicon,V2ContextExtractor,V2CandidateGenerator


def load_development(dataset_path,manifest_path):
    """Validate only approved development sample records; no test image access."""
    path=Path(dataset_path).resolve();manifest_path=Path(manifest_path).resolve()
    if path.name!='dataset_a.json' or 'final_holdout' in str(path):raise DataLeakageError('v2 development accepts original Dataset A only')
    import ijson
    manifest=json.loads(manifest_path.read_text())
    development=set(manifest['development']);internal=set(manifest['internal_test'])
    if development&internal:raise DataLeakageError('Split membership overlap')
    with path.open('rb') as f:metadata=next(ijson.items(f,'metadata',use_float=True))
    if metadata['dataset_role']!='development_source' or metadata['dataset_name']!=manifest['dataset_name']:
        raise DataLeakageError('Development source/manifest mismatch')
    rows=[];seen=set()
    with path.open('rb') as f:
        for row in ijson.items(f,'samples.item',use_float=True):
            sid=row['sample_id']
            if sid in seen:raise DataLeakageError('Duplicate source sample ID')
            seen.add(sid)
            if sid not in development:continue  # never inspect excluded references/images
            row['image']=path.parent/row['image'];rows.append(ExperimentSample(**row))
    if seen!=development|internal or {s.sample_id for s in rows}!=development:raise DataLeakageError('Dataset/split ID coverage mismatch')
    groups=defaultdict(list)
    for sample in rows:groups[sample.group_id or str(sample.image)].append(sample)
    if any(sorted(s.target_level.value for s in v)!=['A2','B1','B2'] for v in groups.values()):raise DataLeakageError('Development variants incomplete')
    dataset=ExperimentDataset(DatasetMetadata(**{**metadata,'number_of_samples':len(rows)}),tuple(rows))
    return DatasetPartition(dataset,Split.DEVELOPMENT,dataset.samples)


class DevelopmentGate:
    def __init__(self,partition):
        require_development(partition)
        self.paths={s.image.resolve() for s in partition.samples}
        self.ids={s.sample_id for s in partition.samples}
        self.groups={s.group_id for s in partition.samples}

    def check(self,sample):
        if sample.sample_id not in self.ids or sample.image.resolve() not in self.paths or sample.group_id not in self.groups:
            raise DataLeakageError('Inference/cache access outside approved development')


def stats(values):
    import numpy as np
    a=np.asarray(values,float)
    if not len(a):return {'n':0,'mean':None,'median':None,'std':None,'variance':None,'zero_rate':None}
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),'std':float(a.std()),'variance':float(a.var()),
        'min':float(a.min()),'max':float(a.max()),'zero_rate':float(np.mean(a==0))}


def corr(x,y):
    import numpy as np
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})


def compare(partition,config,base,*,pipeline=None,nlp=None,lexicon=None,progress=print):
    """One fixed version pair; no model/parameter selection and no ranking metrics."""
    require_development(partition);gate=DevelopmentGate(partition)
    worker=config.get('_worker')
    if worker is not None and (len(worker)!=2 or any(isinstance(v,bool) or not isinstance(v,int) for v in worker) or worker[1]<1 or not 0<=worker[0]<worker[1]):
        raise ValueError('Worker must be index/count within valid range')
    output=Path(config['output_dir']).resolve()
    if output.is_relative_to(Path('results/scientific-coco-sun-v1').resolve()) or output.is_relative_to(Path('data/final_holdout_v2').resolve()):raise DataLeakageError('Protected output location')
    method=V2Config(**config['v2']);nlp=nlp or SpacyEnglish(method);lexicon=lexicon or WordNetLexicon(method)
    pipeline=pipeline or base.build_pipeline()
    # No pipeline.rank_vocabulary(), ranker, optimizer or evaluation runner call.
    gen1=VocabularyCandidateGenerator();ext1=RuleBasedContextExtractor()
    gen2=V2CandidateGenerator(nlp,lexicon,pipeline.scorer.cefr.provider,pipeline.scorer.educational.provider,method)
    ext2=V2ContextExtractor(nlp,lexicon,method)
    vis={'v1':pipeline.scorer.visual,'v2':VisualRelevanceScorer(base.visual,normalizer=nlp)}
    ctx={'v1':pipeline.scorer.contextual,'v2':ContextualSuitabilityScorer(base.contextual,normalizer=nlp)}
    groups=defaultdict(list)
    for sample in partition.samples:groups[sample.group_id].append(sample)
    limit=config['development_images']
    if isinstance(limit,bool) or not isinstance(limit,int) or limit<1 or limit>len(groups):raise ValueError('development_images outside approved development pool')
    chosen=sorted(random.Random(config['random_seed']).sample(sorted(groups),limit))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'development_diagnostics.json').exists():raise FileExistsError('Completed development comparison exists; use a new output directory')
    from ..inference.runtime import pipeline_inference_metadata
    for component in (pipeline.detector,pipeline.context_analyzer.backend,pipeline.scorer.semantic.backend):
        if callable(getattr(component,'load',None)):component.load()
    import torch
    if 'cpu_threads' in config:torch.set_num_threads(config['cpu_threads'])
    inference=pipeline_inference_metadata(pipeline)
    binding={'cpu_threads':torch.get_num_threads(),'method_version':'v2','base_config':base.to_dict(),'v2':asdict(method),'development_ids':sorted(gate.ids),
        'selected_groups':chosen,'dataset_sha256':file_hash(config['dataset_a']),
        'split_sha256':file_hash(config['split_manifest']),'models':inference,
        'lexical_resources_sha256':{str(p):file_hash(p) for p in (base.cefr_lexicon,base.lexical_statistics)},
        'wordnet':getattr(lexicon,'metadata',{}),'nlp':getattr(nlp,'resource_metadata',{}),
        'code_sha256':{str(p.resolve()):file_hash(p) for p in (Path(__file__),Path(__file__).with_name('method.py'))}}
    checkpoint=output/'development_evidence';checkpoint.mkdir(exist_ok=True)
    manifest=checkpoint/'binding.json'
    if manifest.exists() and json.loads(manifest.read_text())!=binding:raise DataLeakageError('Development checkpoint binding changed')
    atomic_json(manifest,binding);reused=0;computed=0
    imported={}
    sources=list(config.get('evidence_sources',()))
    if config.get('evidence_source'):sources.append(config['evidence_source'])
    for source in sources:
        source=Path(source).resolve()
        if 'scientific-coco-sun-v1' in str(source) or 'final_holdout' in str(source):
            raise DataLeakageError('Held-out/v1 caches cannot be scanned for v2 evidence')
        original_binding=json.loads((source/'binding.json').read_text())
        for name in ('dataset_sha256','split_sha256','development_ids','models'):
            if original_binding[name]!=binding[name]:raise DataLeakageError('Imported development evidence binding mismatch')
        for name in ('detector','context'):
            if original_binding['base_config'][name]!=binding['base_config'][name]:raise DataLeakageError('Image model configuration changed')
        if not set(original_binding['selected_groups'])<=gate.groups:raise DataLeakageError('Source evidence includes non-development groups')
        for source_file in source.glob('*.json'):
            if source_file.name=='binding.json':continue
            document=json.loads(source_file.read_text());key=document['key']
            if key['binding']!=digest(original_binding) or digest(document['payload'])!=document['payload_hash'] or key['group'] not in gate.groups:
                raise DataLeakageError('Imported development evidence corrupt or foreign')
            imported[key['group']]=(key['image_sha256'],document['payload'])
    imported_count=0
    per_sample=[];per_image=[];provenance=Counter();score_arrays={v:{c:[] for c in ('context','visual','semantic')} for v in ('v1','v2')}
    for n,group in enumerate(chosen,1):
        if worker is not None and (n-1)%worker[1]!=worker[0]:continue
        variants=sorted(groups[group],key=lambda s:s.target_level.value);sample=variants[0];gate.check(sample)
        key={'binding':digest(binding),'group':group,'image_sha256':file_hash(sample.image)}
        if sample.image_sha256!=key['image_sha256']:raise DataLeakageError('Development image hash changed')
        destination=checkpoint/(digest(key)+'.json')
        if destination.exists():
            document=json.loads(destination.read_text())
            if document['key']!=key or digest(document['payload'])!=document['payload_hash']:raise DataLeakageError('Development evidence checkpoint corrupted')
            payload=document['payload'];reused+=1
            objects=[DetectedObject(**{**o,'bbox':tuple(o['bbox'])}) for o in payload['objects']]
            caption=CaptionResult(**payload['caption'])
        elif group in imported:
            digest_image,raw=imported[group]
            if digest_image!=key['image_sha256']:raise DataLeakageError('Imported image bytes differ')
            payload={'objects':raw['objects'],'caption':raw['caption']}
            objects=[DetectedObject(**{**o,'bbox':tuple(o['bbox'])}) for o in payload['objects']]
            caption=CaptionResult(**payload['caption']);reused+=1;imported_count+=1
        else:
            image=load_image(sample.image)
            try:objects=pipeline.detector.detect(image);caption=pipeline.context_analyzer.backend.generate(image)
            finally:image.rgb.close()
            payload={'objects':[asdict(o) for o in objects],'caption':asdict(caption)}
            computed+=1
        contexts={'v1':ext1.extract(caption,objects),'v2':ext2.extract(caption,objects)}
        candidates={'v1':gen1.generate(objects,contexts['v1']),'v2':gen2.generate(objects,contexts['v2'])}
        union=sorted({c.word for values in candidates.values() for c in values})
        if 'semantic' not in payload:
            image=load_image(sample.image)
            try:semantics=pipeline.scorer.semantic.score_batch([VocabularyCandidate(w) for w in union],image)
            finally:image.rgb.close()
            payload['semantic']=dict(zip(union,semantics))
            atomic_json(destination,{'key':key,'payload':payload,'payload_hash':digest(payload)})
        else:
            if set(payload['semantic'])!=set(union):raise DataLeakageError('Cached text candidate set changed')
        for version in ('v1','v2'):
            context=contexts[version];pool=candidates[version];words={c.word for c in pool}
            for candidate in pool:
                for source in candidate.sources:provenance[version,source]+=1
                score_arrays[version]['context'].append(ctx[version].evaluate(candidate,objects,context).final_score)
                score_arrays[version]['visual'].append(vis[version].evaluate(candidate,objects).final_score)
                score_arrays[version]['semantic'].append(payload['semantic'][candidate.word])
            fields=('scene_labels','actions','roles','attributes','related_concepts')
            per_image.append({'version':version,'group_id':group,'candidate_count':len(pool),'zero_candidates':not pool,
                **{f+'_count':len(getattr(context,f)) for f in fields},
                'all_structured_empty':all(not getattr(context,f) for f in fields[:4]),
                'context_concept_count':len(set(w for f in fields for w in getattr(context,f))),
                'truncated':any(c.metadata.get('truncated',False) for c in pool)})
            for variant in variants:
                gate.check(variant)
                reference={w for w,g in variant.reference_relevance.items() if g>0};available=reference&words
                per_sample.append({'version':version,'sample_id':variant.sample_id,'group_id':group,'level':variant.target_level.value,
                    'candidate_count':len(pool),'reference_positive_items':len(reference),'covered':len(available),'absent':len(reference-words),
                    'candidate_reference_coverage':len(available)/len(reference) if reference else 0,
                    'candidate_conditioned_recall_at_5_ceiling':min(5,len(available))/len(reference) if reference else 0})
        progress(f'Development evidence {n}/{len(chosen)}; reused={reused}; computed={computed}; group={group}')
    if worker is not None:
        return {'worker':worker,'evidence_reused':reused,'evidence_computed':computed}
    coverage=[];context_summary=[]
    for version in ('v1','v2'):
        for level in ('ALL','A2','B1','B2'):
            rows=[r for r in per_sample if r['version']==version and (level=='ALL' or r['level']==level)]
            positive=sum(r['reference_positive_items'] for r in rows);absent=sum(r['absent'] for r in rows)
            coverage.append({'version':version,'target_level':level,'n_image_levels':len(rows),'n_images':len(chosen),
                **{'candidate_'+k:v for k,v in stats([r['candidate_count'] for r in rows]).items()},
                'candidate_count_distribution':dict(sorted(Counter(r['candidate_count'] for r in rows).items())),
                'reference_positive_items':positive,'reference_positives_absent':absent,'absent_fraction':absent/positive if positive else 0,
                'reference_item_coverage_micro':(positive-absent)/positive if positive else 0,
                'reference_item_coverage_macro':stats([r['candidate_reference_coverage'] for r in rows])['mean'],
                'candidate_conditioned_recall_at_5_ceiling_mean':stats([r['candidate_conditioned_recall_at_5_ceiling'] for r in rows])['mean']})
        image_rows=[r for r in per_image if r['version']==version];a=score_arrays[version]
        context_summary.append({'version':version,'n_images':len(image_rows),
            **{f+'_nonempty_fraction':sum(r[f+'_count']>0 for r in image_rows)/len(image_rows) for f in ('scene_labels','actions','roles','attributes','related_concepts')},
            'all_structured_empty_fraction':sum(r['all_structured_empty'] for r in image_rows)/len(image_rows),
            'zero_candidates_fraction':sum(r['zero_candidates'] for r in image_rows)/len(image_rows),
            'context_concepts':stats([r['context_concept_count'] for r in image_rows]),'context_scores':stats(a['context']),
            'context_visual_pearson':corr(a['context'],a['visual']),'context_semantic_pearson':corr(a['context'],a['semantic']),
            'truncated_images':sum(r['truncated'] for r in image_rows)})
    provenance_rows=[{'version':v,'source':s,'candidate_source_events':n,
        'fraction_of_candidate_events':n/sum(r['candidate_count'] for r in per_image if r['version']==v)} for (v,s),n in sorted(provenance.items())]
    write_csv(output/'candidate_coverage_v1_vs_v2.csv',coverage);write_csv(output/'candidate_provenance.csv',provenance_rows)
    write_csv(output/'context_coverage_v1_vs_v2.csv',context_summary);write_csv(output/'development_per_sample.csv',per_sample)
    write_csv(output/'development_per_image.csv',per_image)
    result={'method_version':'v2','scope':'fixed development-only pilot; not full development population' if limit<len(groups) else 'full development partition',
        'development_images_available':len(groups),'images_analyzed':limit,'image_levels_analyzed':3*limit,
        'seed':config['random_seed'],'selected_groups':chosen,'coverage':coverage,'context':context_summary,'provenance':provenance_rows,
        'evidence_reused':reused,'image_evidence_imported':imported_count,'evidence_computed':computed,'binding':binding,
        'no_heldout_access':True,'ranking_metrics_computed':False,'weight_optimization_performed':False,
        'weights_unchanged':base.weights.as_dict(),'empty_reference_policy':'zero coverage/ceiling; micro denominator excludes empty sets'}
    atomic_json(output/'development_diagnostics.json',result)
    _report(output,result)
    return result


def _report(output,result):
    get=lambda version:next(r for r in result['coverage'] if r['version']==version and r['target_level']=='ALL')
    a,b=get('v1'),get('v2');x,y=result['context']
    lines=['# v2 development-only comparison','',f"Scope: {result['scope']}; {result['images_analyzed']} of {result['development_images_available']} physical development images, all three CEFR levels. Seed 42; selection fixed before inference or diagnostics.",
        '', 'No internal-test, SUN or final-holdout outcomes/images were processed. No ranking metrics, tuning, weight optimization or final evaluation ran. References were used only after candidate generation for development coverage measurement.',
        '', '| Quantity | v1 | v2 |','|---|---:|---:|',
        f"| Micro positive-reference coverage | {1-a['absent_fraction']:.6f} | {1-b['absent_fraction']:.6f} |",
        f"| Mean candidate-conditioned Recall@5 ceiling | {a['candidate_conditioned_recall_at_5_ceiling_mean']:.6f} | {b['candidate_conditioned_recall_at_5_ceiling_mean']:.6f} |",
        f"| Mean / median candidate count | {a['candidate_mean']:.3f} / {a['candidate_median']:.1f} | {b['candidate_mean']:.3f} / {b['candidate_median']:.1f} |",
        f"| Absent positive-reference events | {a['reference_positives_absent']} | {b['reference_positives_absent']} |",
        f"| All four structured fields empty | {x['all_structured_empty_fraction']:.2%} | {y['all_structured_empty_fraction']:.2%} |",
        f"| Context variance / zero rate | {x['context_scores']['variance']:.6f} / {x['context_scores']['zero_rate']:.2%} | {y['context_scores']['variance']:.6f} / {y['context_scores']['zero_rate']:.2%} |",
        f"| Context–Visual Pearson | {x['context_visual_pearson']} | {y['context_visual_pearson']} |",
        f"| Context–Semantic Pearson | {x['context_semantic_pearson']} | {y['context_semantic_pearson']} |",'',
        'v1 already splits detector labels, structured units and the entire caption through simplemma; its short single BLIP caption limits independent vocabulary compared with five human references. The tiny caption-rule inventory requires specific subject/preposition patterns and has no roles. POS labels alone do not solve this coverage issue.', '',
        'v2 uses pinned spaCy contextual lemmas/POS/dependencies and WordNet 3.0 first-sense synonyms plus one immediate non-root hypernym, at most three accepted expansions per anchor and 64 total candidates. The image-derived v1 lexical forms remain the base for compatibility with unchanged resource/reference normalization; additions require actual existing CEFR/frequency entries. Unknown base entries retain explicit existing scorer policies, never invented lexical values; base evidence precedes expansions. Multiword expressions are retained as metadata. Explicit noun scenes/roles use ontology ancestors; all affirmative verbs and supported adjectives are extracted. Detector facts remain separately provenanced. No action-to-occupation guessing occurs.', '',
        'The Context formula and internal weights remain unchanged; its v2 normalizer receives the same POS-aware lemmas used in candidate extraction. Caption-derived fields still count as one producing origin, not independent channels. The final ranking weights are retained from the development-selected v1 configuration, not manually increased.', '',
        'The shared YOLO/BLIP/CLIP configurations are identical between comparisons. Each image is encoded once for the union of text candidates; the same cached evidence is reused across CEFR variants. Atomic completed evidence caches bind source/split hashes, code, method settings, model revisions/checksums and runtime packages. No held-out cache is scanned.', '',
        'Limitations: first-sense WordNet hypotheses can select a wrong sense; immediate hypernyms can be generic; strict resource filtering can discard valid vocabulary; the NLP model is trained on general written text, not caption judgments. Finite caps can truncate candidates. Richer structured fields are not proof of educational usefulness or independent Context predictive value. A pilot result is not a full-development/generalization conclusion. No parameter was changed in response to these diagnostics.', '',
        'See CSVs for per-level coverage, provenance memberships (overlapping sources, not independent evidence), context coverage and per-image records. See docs/V2_DEVELOPMENT.md and configs/experiment.v2.development.json for the opt-in implementation and reproduction commands. v1 source defaults and all existing artifacts are unchanged.']
    (output/'V2_DEVELOPMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
