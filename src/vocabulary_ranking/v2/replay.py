"""Reconstruct development criteria exclusively from compatible completed evidence."""
from dataclasses import asdict, replace
import json
from pathlib import Path

from ..datasets.schema import require_development, DataLeakageError
from ..evaluation.checkpoints import atomic_json, digest, file_hash
from ..models import DetectedObject
from ..context.captioning import CaptionResult
from ..context.extraction import RuleBasedContextExtractor
from ..vocabulary.generator import VocabularyCandidateGenerator
from ..cefr.provider import LocalCEFRProvider
from ..lexical.statistics import LocalLexicalStatisticsProvider
from ..criteria.visual import VisualRelevanceScorer
from ..criteria.contextual import ContextualSuitabilityScorer
from ..criteria.cefr import CEFRSuitabilityScorer
from ..criteria.educational import EducationalValueScorer
from .development import DevelopmentGate
from .method import V2Config, SpacyEnglish, WordNetLexicon, V2ContextExtractor, V2CandidateGenerator


def verify_binding(binding, partition, base, method, dataset, split, nlp, lexicon):
    require_development(partition)
    gate=DevelopmentGate(partition)
    if binding['development_ids']!=sorted(gate.ids) or set(binding['selected_groups'])!=gate.groups:
        raise DataLeakageError('Evidence must contain exactly the original development groups')
    if binding['base_config']!=base.to_dict() or binding['v2']!=asdict(method):raise DataLeakageError('Evidence configuration mismatch')
    if binding['dataset_sha256']!=file_hash(dataset) or binding['split_sha256']!=file_hash(split):raise DataLeakageError('Evidence dataset/split mismatch')
    if binding['nlp']!=nlp.resource_metadata or binding['wordnet']!=lexicon.metadata:raise DataLeakageError('NLP evidence mismatch')
    for filename,expected in {**binding['code_sha256'],**binding['lexical_resources_sha256']}.items():
        if file_hash(filename)!=expected:raise DataLeakageError('Evidence code/resource changed')
    return gate


def reconstruct(partition, base, config, dataset, split, evidence_dir, output, parameters, progress=print):
    """No YOLO/BLIP/CLIP load/encode calls; missing text scores fail closed."""
    require_development(partition)
    evidence=Path(evidence_dir).resolve();output=Path(output).resolve()
    if 'scientific-coco-sun-v1' in str(evidence) or 'final_holdout' in str(evidence):raise DataLeakageError('Protected evidence source')
    method=V2Config(**config);nlp=SpacyEnglish(method);lexicon=WordNetLexicon(method)
    original=json.loads((evidence/'binding.json').read_text())
    gate=verify_binding(original,partition,base,method,dataset,split,nlp,lexicon)
    if base.normalization_strategy!='identity':raise DataLeakageError('This predeclared protocol uses identity; no normalization fit')
    # Original preprocessing snapshot was archived by the prior development run.
    archive=evidence.parent/'code_snapshots/v1_components/source_hashes.json'
    baseline_hashes=json.loads(archive.read_text())
    for filename,sha in baseline_hashes.items():
        if file_hash(Path('src/vocabulary_ranking')/filename)!=sha:raise DataLeakageError('Baseline/preprocessing source changed')
    model_files={}
    for m in original['models']['models'].values():
        if isinstance(m['weights_sha256'],dict):
            paths={str(Path(m['snapshot_path'])/p):h for p,h in m['weights_sha256'].items()}
        else:paths={m['checkpoint_path']:m['weights_sha256']}
        for filename,sha in paths.items():
            if file_hash(filename)!=sha:raise DataLeakageError('Pinned neural weights changed')
        model_files.update(paths)
    binding={'source_binding_hash':digest(original),'source_method':asdict(method),'parameters':parameters,'base':base.to_dict(),
             'source_inputs':{'dataset_sha256':original['dataset_sha256'],'split_sha256':original['split_sha256'],
                              'development_ids_sha256':digest(original['development_ids']),'selected_groups_sha256':digest(original['selected_groups'])},
             'dataset_metadata':asdict(partition.dataset.metadata),'lexical_resources_sha256':original['lexical_resources_sha256'],
             'linguistic_resources':{'nlp':original['nlp'],'wordnet':original['wordnet']},
             'preprocessing_version':'strict-runtime-rgb-exif-v1','baseline_source_hashes':baseline_hashes,
             'models':original['models'],'model_files_sha256':model_files,
             'implementation_sha256':{str(Path(__file__).resolve()):file_hash(__file__)}}
    cache=output/'score_cache';cache.mkdir(parents=True,exist_ok=True)
    marker=cache/'binding.json'
    if marker.exists() and json.loads(marker.read_text())!=binding:raise DataLeakageError('Reconstructed score cache mismatch')
    atomic_json(marker,binding)
    cefr=LocalCEFRProvider(base.cefr_lexicon);frequency=LocalLexicalStatisticsProvider(base.lexical_statistics)
    level=CEFRSuitabilityScorer(cefr,base.cefr);education=EducationalValueScorer(frequency,base.educational)
    visual=VisualRelevanceScorer(base.visual,normalizer=nlp)
    context2=ContextualSuitabilityScorer(base.contextual,normalizer=nlp)
    context1=ContextualSuitabilityScorer(base.contextual)
    extractor2=V2ContextExtractor(nlp,lexicon,method);extractor1=RuleBasedContextExtractor();generator1=VocabularyCandidateGenerator()
    generators={p['name']:V2CandidateGenerator(nlp,WordNetLexicon(replace(method,**p['values'])),cefr,frequency,replace(method,**p['values'])) for p in parameters}
    groups={}
    for s in partition.samples:groups.setdefault(s.group_id,[]).append(s)
    records={};reused=0;educational_cache={};level_cache={}
    for number,group in enumerate(sorted(groups),1):
        variants=sorted(groups[group],key=lambda s:s.target_level.value);sample=variants[0];gate.check(sample)
        image_sha=file_hash(sample.image)
        if image_sha!=sample.image_sha256:raise DataLeakageError('Development image changed')
        key={'binding':digest(original),'group':group,'image_sha256':image_sha}
        raw_doc=json.loads((evidence/(digest(key)+'.json')).read_text());raw=raw_doc['payload']
        if raw_doc['key']!=key or raw_doc['payload_hash']!=digest(raw):raise DataLeakageError('Incomplete/corrupt source evidence')
        destination=cache/(digest({'group':group,'binding':digest(binding),'source_payload':raw_doc['payload_hash']})+'.json')
        if destination.exists():
            document=json.loads(destination.read_text())
            if document['binding']!=digest(binding) or document['payload_hash']!=digest(document['payload']):raise DataLeakageError('Corrupt reconstructed score cache')
            payload=document['payload'];reused+=1
        else:
            objects=[DetectedObject(**{**o,'bbox':tuple(o['bbox'])}) for o in raw['objects']];caption=CaptionResult(**raw['caption'])
            if caption.model!=base.context.model or caption.revision!=base.context.revision:raise DataLeakageError('Caption model identity mismatch')
            c1=extractor1.extract(caption,objects);c2=extractor2.extract(caption,objects)
            pools={name:g.generate(objects,c2) for name,g in generators.items()};pools['v1_candidates']=generator1.generate(objects,c1)
            shared={}
            for pool in pools.values():
                for candidate in pool:
                    if candidate.word not in raw['semantic']:raise DataLeakageError('Uncached CLIP text: parameter candidate not a valid cached subset')
                    if candidate.word in shared:continue
                    if candidate.word not in educational_cache:educational_cache[candidate.word]=education.evaluate(candidate).final_score
                    shared[candidate.word]=[visual.evaluate(candidate,objects).final_score,raw['semantic'][candidate.word],educational_cache[candidate.word],
                        context2.evaluate(candidate,objects,c2).final_score,context1.evaluate(candidate,objects,c1).final_score]
                    for variant in variants:
                        level_key=(candidate.word,variant.target_level)
                        if level_key not in level_cache:level_cache[level_key]=level.evaluate(candidate,variant.target_level).final_score
            fields=('scene_labels','actions','roles','attributes','related_concepts')
            payload={'group_id':group,'caption':caption.text,'context_counts':{f:len(getattr(c2,f)) for f in fields},
                     'context_concepts':len(set(w for f in fields for w in getattr(c2,f))),'variants':{}}
            for name,pool in pools.items():
                # These scorers depend on the word/evidence, not candidate source
                # tags. Reuse exact shared values across parameter subsets.
                common=[shared[c.word] for c in pool]
                for variant in variants:
                    gate.check(variant)
                    values=[[r[0],r[1],level_cache[c.word,variant.target_level],r[2],r[3]] for c,r in zip(pool,common)]
                    payload['variants'][name+'|'+variant.target_level.value]={'words':[c.word for c in pool],'scores':values,
                        'v1_context_scores':[r[4] for r in common],'sources':[c.sources for c in pool],
                        'expansion_evidence':[[e for e in c.metadata.get('evidence',()) if 'anchor' in e] for c in pool]}
            atomic_json(destination,{'binding':digest(binding),'payload':payload,'payload_hash':digest(payload)})
        records[group]=payload
        if number%100==0:progress(f'Reconstruct {number}/{len(groups)}; score cache reused={reused}; neural inference=0')
    return records,binding
