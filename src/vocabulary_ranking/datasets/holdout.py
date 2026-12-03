"""Create-once COCO train blind holdout; annotations only, no inference/metrics.

Selection v1: assign each image its globally rarest official object label
(alphabetic ties), allocate proportional largest-remainder quotas, and shuffle
sorted IDs within sorted strata using a private Random(seed). Validate the entire
source before selection. Invalid files and exact previously-used/duplicate hashes
are excluded deterministically. No lexical/reference outcome enters selection.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import csv
import json
from math import floor, isfinite
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from PIL import Image

from .builders import _unique, TARGETS
from .ground_truth import AnnotationReferenceBuilder
from .loading import read_json
from .schema import (DatasetMetadata, ExperimentDataset, ExperimentSample,
                     DatasetValidationError, DataLeakageError, DatasetRole)
from ..vision.preprocessing import load_image
from ..vision.errors import ImageInputError

ALGORITHM = 'coco-train-blind-v1-rarest-label-largest-remainder-seeded-shuffle'
RULE = '(2*object_presence+caption_fraction)*max(0,1-abs(cefr-target)/2)'


def file_sha(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def plain(value):
    if isinstance(value,Enum):return value.value
    if isinstance(value,Path):return str(value)
    if is_dataclass(value):return {f.name:plain(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,Mapping):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(plain(value),indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')


def write_csv(path,rows,columns):
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def select_ids(strata, count=2000, seed=42):
    """Exact proportional quotas; tied remainders prefer alphabetical stratum.

    Input order invariant. No minimum per category: a tiny stratum may receive
    zero images. Multi-label marginals are approximate, group integrity exact.
    """
    if isinstance(count,bool) or not isinstance(count,int) or count<=0 or count>len(strata):
        raise DatasetValidationError('Insufficient valid independent images for exact holdout size')
    if isinstance(seed,bool) or not isinstance(seed,int):raise DatasetValidationError('Seed must be integer')
    groups=defaultdict(list)
    for image_id,label in sorted(strata.items()):groups[label].append(image_id)
    ideal={k:count*len(v)/len(strata) for k,v in groups.items()}
    quotas={k:floor(v) for k,v in ideal.items()}
    for label in sorted(groups,key=lambda k:(-(ideal[k]-quotas[k]),k))[:count-sum(quotas.values())]:quotas[label]+=1
    rng=random.Random(seed);selected=[]
    for label in sorted(groups):
        rng.shuffle(groups[label]);selected.extend(groups[label][:quotas[label]])
    return sorted(selected),quotas


def validate_source_image(item):
    image_id,path,dimensions=item
    try:
        prepared=load_image(path);prepared.rgb.close()
        with Image.open(path) as opened:
            if opened.size!=tuple(dimensions):raise DatasetValidationError('Encoded dimensions differ from annotation')
        return image_id,file_sha(path),None
    except (ImageInputError,OSError,ValueError,SyntaxError,Image.DecompressionBombError) as exc:
        actual=None
        try:
            with Image.open(path) as opened:actual=opened.format
        except Exception:pass
        return image_id,None,{'image_id':image_id,'path':str(path),'extension':path.suffix,
                             'actual_format':actual,'reason':type(exc).__name__+': '+str(exc)}


def dhash(path):
    """Deterministic 64-bit horizontal dHash on EXIF-oriented runtime RGB.

    Flag Hamming distance <=4; never automatically remove or adjudicate matches.
    Coarse hashes can collide for unrelated images and are not proof of leakage.
    """
    prepared=load_image(path)
    try:
        small=prepared.rgb.convert('L').resize((9,8),Image.Resampling.BILINEAR)
        pixels=list(small.get_flattened_data() if hasattr(small,'get_flattened_data') else small.getdata());small.close()
        bits=[pixels[y*9+x]>pixels[y*9+x+1] for y in range(8) for x in range(8)]
        return sum(int(v)<<i for i,v in enumerate(bits))
    finally:prepared.rgb.close()


def near_duplicates(selected,previous):
    rows=[]
    for i,(identity,path) in enumerate(sorted(selected.items())):
        value=dhash(path)
        for other,other_path,other_value,scope in previous:
            distance=(value^other_value).bit_count()
            if distance<=4:rows.append({'image_id':identity,'image_path':str(path),'other_id':other,
                'other_path':str(other_path),'scope':scope,'hamming_distance':distance,
                'status':'candidate only; no automatic exclusion; independent review required'})
        previous.append((identity,path,value,'within_holdout'))
    return rows


def _existing_images(paths):
    sets={};records=[]
    for name,path in zip(('Dataset A','Dataset B'),paths):
        payload=read_json(Path(path));unique={str(Path(s['image']).resolve()):s for s in payload['samples']}
        hashes={}
        for image_path,sample in sorted(unique.items()):
            digest=file_sha(image_path)
            if sample.get('image_sha256')!=digest:raise DataLeakageError(f'{name} recorded image hash mismatch: {image_path}')
            hashes[digest]=image_path;records.append((f'{name}:{sample.get("group_id",sample["sample_id"])}',Path(image_path)))
        sets[name]=hashes
    return sets,records


def verify_holdout(directory, *, verify_images=True):
    """Fail closed on altered manifest, artifact, resource, annotation or image.

    A checksum is tamper-evident accidental-change protection, not a signature:
    someone rewriting both manifest and seal must be detected via archived seal.
    """
    directory=Path(directory);manifest=read_json(directory/'manifest.json')
    expected=(directory/'manifest.sha256').read_text().strip().split()[0]
    if file_sha(directory/'manifest.json')!=expected:raise DataLeakageError('Holdout manifest SHA-256 mismatch')
    if manifest.get('dataset_role')!='final_blind_holdout':raise DataLeakageError('Holdout role changed')
    for filename,digest in manifest['artifact_sha256'].items():
        if file_sha(directory/filename)!=digest:raise DataLeakageError(f'Holdout artifact tampered: {filename}')
    dataset=read_json(directory/'final_holdout.json');samples=dataset['samples'];records=manifest['images']
    if dataset['metadata']['dataset_role']!='final_blind_holdout':raise DataLeakageError('Dataset role changed')
    ids=[r['image_id'] for r in records];hashes=[r['sha256'] for r in records]
    if len(set(ids))!=len(ids) or len(set(hashes))!=len(hashes):raise DataLeakageError('Duplicate frozen physical image')
    if len(records)!=manifest['number_of_physical_images'] or len(samples)!=manifest['number_of_samples']:raise DataLeakageError('Holdout count changed')
    groups=defaultdict(list)
    for sample in samples:groups[sample['group_id']].append(sample)
    if len(groups)!=len(records) or any(sorted(s['target_level'] for s in v)!=sorted(TARGETS) for v in groups.values()):
        raise DataLeakageError('Holdout CEFR grouping changed')
    for record in records:
        group=f'coco_train2017_{record["image_id"]}'
        if group not in groups or any(s['image_sha256']!=record['sha256'] for s in groups[group]):raise DataLeakageError('Manifest/sample grouping mismatch')
        resolved=(Path(manifest['image_root'])/record['relative_path']).resolve()
        if any((directory/s['image']).resolve()!=resolved for s in groups[group]):raise DataLeakageError('Manifest/sample image path mismatch')
        if verify_images:
            prepared=load_image(resolved);prepared.rgb.close()
            if file_sha(resolved)!=record['sha256']:raise DataLeakageError(f'Frozen image changed: {resolved}')
    for path,digest in {**manifest['annotation_sha256'],**manifest['lexical_resources_sha256'],**manifest['v1_dataset_sha256']}.items():
        if file_sha(path)!=digest:raise DataLeakageError(f'Frozen source changed: {path}')
    return manifest


def prepare_holdout(train_root, annotations, *, output_dir='data/final_holdout_v2',
                    dataset_a='data/dataset_a.json',dataset_b='data/dataset_b.json',
                    cefr='data/cefr.csv',frequency='data/lexical_statistics.csv',
                    count=2000,seed=42,workers=8,progress=print):
    """Audit all source images; create atomically once; never evaluate/select models."""
    output=Path(output_dir).resolve()
    if output.exists():raise FileExistsError('Frozen holdout directory exists; verify it instead of regenerating')
    if isinstance(workers,bool) or not isinstance(workers,int) or workers<=0:raise ValueError('workers must be positive')
    root=Path(train_root).resolve();ann=Path(annotations).resolve()
    source_paths=[ann/'instances_train2017.json',ann/'captions_train2017.json']
    instances,captions=(read_json(p) for p in source_paths)
    images=_unique(instances['images'],'train images');caption_images=_unique(captions['images'],'caption images')
    if images!=caption_images:raise DatasetValidationError('COCO instance/caption image metadata disagree')
    categories=_unique(instances['categories'],'categories')
    if any(not isinstance(c.get('name'),str) or not c['name'].strip() for c in categories.values()):raise DatasetValidationError('Malformed category')
    objects=defaultdict(list);human=defaultdict(list);labels=defaultdict(set);degenerate_boxes=0
    for obj in _unique(instances['annotations'],'object annotations').values():
        if obj.get('image_id') not in images or obj.get('category_id') not in categories:raise DatasetValidationError('Foreign annotation')
        bbox=obj.get('bbox')
        if not isinstance(bbox,list) or len(bbox)!=4 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not isfinite(v) for v in bbox) or bbox[2]<0 or bbox[3]<0:raise DatasetValidationError('Malformed object bbox')
        degenerate_boxes+=int(bbox[2]==0 or bbox[3]==0)
        labels[obj['image_id']].add(categories[obj['category_id']]['name']);objects[obj['image_id']].append(obj)
    for caption in _unique(captions['annotations'],'human captions').values():
        if caption.get('image_id') not in images or not isinstance(caption.get('caption'),str) or not caption['caption'].strip():raise DatasetValidationError('Malformed human caption')
        human[caption['image_id']].append(caption)
    paths={}
    for identity,image in sorted(images.items()):
        path=(root/image['file_name']).resolve()
        if not path.is_relative_to(root) or not human[identity]:raise DatasetValidationError('Unsafe image path or missing captions')
        paths[identity]=path
    found={p.resolve() for p in root.rglob('*') if p.is_file()}
    progress(f'Annotations: {len(images)} images; files found: {len(found)}; strict audit starting')
    existing,previous=_existing_images((dataset_a,dataset_b))
    exclusions=[];valid={}
    jobs=[(i,paths[i],(images[i]['width'],images[i]['height'])) for i in sorted(images)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,(identity,digest,error) in enumerate(pool.map(validate_source_image,jobs),1):
            if error:exclusions.append(error)
            else:valid[identity]=digest
            if n%5000==0:progress(f'Strict train audit: {n}/{len(jobs)}; invalid={len(exclusions)}')
    category_frequency=Counter(label for values in labels.values() for label in values)
    strata={};seen={};overlap_exclusions=[];duplicates=[]
    for identity,digest in sorted(valid.items()):
        overlap=[name for name,hashes in existing.items() if digest in hashes]
        if overlap:
            overlap_exclusions.append({'image_id':identity,'path':str(paths[identity]),'sha256':digest,'datasets':overlap});continue
        if digest in seen:
            duplicates.append({'image_id':identity,'same_as_image_id':seen[digest],'sha256':digest});continue
        seen[digest]=identity
        strata[identity]=min(labels[identity],key=lambda label:(category_frequency[label],label)) if labels[identity] else '__no_objects__'
    selected,quotas=select_ids(strata,count,seed)
    chosen_hashes={valid[i] for i in selected}
    if len(chosen_hashes)!=count or any(chosen_hashes & set(v) for v in existing.values()):
        raise DataLeakageError('Selected holdout hash leakage or duplicates')
    progress(f'Selected {len(selected)} independent physical images; constructing unchanged annotation references')
    samples=[]
    for identity in selected:
        group=f'coco_train2017_{identity}'
        annotated_objects=[{**o,'label':categories[o['category_id']]['name']} for o in sorted(objects[identity],key=lambda o:o['id'])]
        annotations_record={'source':'official COCO 2017 train','image_id':identity,'objects':annotated_objects,
            'human_captions':sorted(human[identity],key=lambda c:c['id']),'categories':sorted(labels[identity])}
        for level in TARGETS:samples.append(ExperimentSample(f'{group}_{level}',paths[identity],level,(),{},
            category=strata[identity],group_id=group,image_sha256=valid[identity],annotation_status='pending_expert',reference_annotations=annotations_record))
    dataset=ExperimentDataset(DatasetMetadata('MS COCO 2017 train final blind holdout v2','2017-train-holdout-v1',
        DatasetRole.FINAL_BLIND_HOLDOUT,'https://cocodataset.org/; official train2017 annotations',len(samples)),tuple(samples))
    references=AnnotationReferenceBuilder(cefr,frequency);dataset=references.references(dataset)
    progress('Perceptual dHash candidate check: selected images against v1 and one another; no automatic removal')
    prior=[(identity,path,dhash(path),'v1') for identity,path in sorted(previous)]
    near=near_duplicates({i:paths[i] for i in selected},prior)
    metadata={'source_dataset':'MS COCO 2017 train','source_version':'train2017','dataset_role':'final_blind_holdout',
        'seed':seed,'selection_algorithm':ALGORITHM,'selection_rules':__doc__,'number_of_physical_images':count,
        'number_of_samples':3*count,'target_levels':list(TARGETS),'train_annotation_images':len(images),
        'official_zero_extent_object_boxes':degenerate_boxes,
        'zero_extent_policy':'Retain official label annotations; reference-v1 uses category presence only, not bbox geometry. Negative/nonfinite extents rejected.',
        'train_files_found':len(found),'valid_images_available':len(valid),'eligible_independent_unique_images':len(strata),
        'invalid_exclusions':exclusions,'prior_dataset_hash_exclusions':overlap_exclusions,'duplicate_source_exclusions':duplicates,
        'selected_duplicate_hashes':0,'selected_overlap_dataset_a':0,'selected_overlap_dataset_b':0,
        'near_duplicate_method':'Pillow EXIF-oriented RGB -> grayscale bilinear 9x8 horizontal 64-bit dHash; Hamming <=4; candidates only',
        'near_duplicate_candidates':len(near),'primary_stratum_quotas':quotas,
        'selected_category_distribution':dict(Counter(label for i in selected for label in labels[i])),
        'created_at':datetime.now(timezone.utc).isoformat(),'python_version':platform.python_version(),
        'prohibited_operations':['tuning','threshold selection','normalization fitting','development CV','model selection','development ablation'],
        'v2_development_boundary':'Only original Dataset A development partition. Original internal test, SUN and this holdout are forbidden for v2 selection.'}
    try:metadata['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):metadata['git_commit']=None
    from importlib.metadata import version
    metadata['dependency_versions']={name:version(name) for name in ('Pillow','simplemma')}
    source_code=[Path(__file__),Path(__file__).with_name('ground_truth.py'),Path(__file__).parent.parent/'vocabulary/normalization.py',Path(__file__).parent.parent/'vision/preprocessing.py']
    metadata['code_sha256']={str(p.resolve()):file_sha(p) for p in source_code}
    report={'type':'reference cardinality only; no predictions or performance metrics',
        'per_level':{level:{'samples':sum(s.target_level.value==level for s in dataset.samples),
          'reference_size_distribution':dict(sorted(Counter(len(s.reference_vocabulary) for s in dataset.samples if s.target_level.value==level).items()))}
          for level in TARGETS},'reference_version':'reference-v1','relevance_rule':RULE}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.holdout-preparing-',dir=output.parent) as temporary:
        stage=Path(temporary)
        payload=plain(dataset)
        for sample in payload['samples']:sample['image']=os.path.relpath(sample['image'],output)
        write_json(stage/'final_holdout.json',payload);write_json(stage/'selection_metadata.json',metadata);write_json(stage/'reference_statistics.json',report)
        write_csv(stage/'near_duplicate_candidates.csv',near,['image_id','image_path','other_id','other_path','scope','hamming_distance','status'])
        image_records=[{'image_id':i,'relative_path':paths[i].relative_to(root).as_posix(),'sha256':valid[i],'primary_stratum':strata[i]} for i in selected]
        write_csv(stage/'image_hashes.csv',image_records,['image_id','relative_path','sha256','primary_stratum'])
        manifest={**{k:metadata[k] for k in ('source_dataset','source_version','dataset_role','seed','selection_algorithm','number_of_physical_images','number_of_samples','target_levels','created_at','git_commit','code_sha256','dependency_versions')},
            'image_root':str(root),'images':image_records,'annotation_sha256':{str(p):file_sha(p) for p in source_paths},
            'lexical_resources_sha256':references.resources,'v1_dataset_sha256':{str(Path(p).resolve()):file_sha(p) for p in (dataset_a,dataset_b)},
            'reference_version':'reference-v1','reference_rule':RULE,
            'artifact_sha256':{p.name:file_sha(p) for p in sorted(stage.iterdir()) if p.is_file()}}
        write_json(stage/'manifest.json',manifest)
        (stage/'manifest.sha256').write_text(file_sha(stage/'manifest.json')+'  manifest.json\n')
        if output.exists():raise FileExistsError('Holdout directory appeared during preparation; refusing overwrite')
        # Atomic publication on the same filesystem; no partially prepared holdout.
        os.rename(stage,output)
    verify_holdout(output)
    progress(f'Frozen holdout: {output}; manifest SHA-256={file_sha(output/"manifest.json")}')
    return metadata
