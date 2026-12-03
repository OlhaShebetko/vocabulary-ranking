"""Independent annotation-derived references; no vision or ranking imports."""
from collections import defaultdict, Counter
from dataclasses import replace
from hashlib import sha256
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from ..cefr.provider import LocalCEFRProvider
from ..lexical.statistics import LocalLexicalStatisticsProvider
from ..vocabulary.normalization import EnglishLexicalNormalizer
from .schema import ExperimentDataset, DatasetValidationError


class AnnotationReferenceBuilder:
    """Fixed reference-v1: g=(2*O+H)*max(0,1-|level-target|/2).

    O is presence as a single-word official category lemma; H is the proportion
    of independent human captions containing that lemma (once per caption).
    Unknown CEFR / missing lexical-statistics entries are omitted and counted.
    SUN uses O=0,H=1 for normalized scene-label tokens, explicitly scene-only.
    No threshold/lambda/weights are selected using evaluation predictions.
    """
    def __init__(self, cefr_lexicon, lexical_statistics):
        self.cefr = LocalCEFRProvider(cefr_lexicon)
        self.frequency = LocalLexicalStatisticsProvider(lexical_statistics)
        self.normalizer = EnglishLexicalNormalizer()
        self.resources = {str(Path(p).resolve()): sha256(Path(p).read_bytes()).hexdigest()
                          for p in (cefr_lexicon, lexical_statistics)}
        self._units = {}

    def references(self, dataset):
        output = []
        for sample in dataset.samples:
            annotations = sample.reference_annotations or {}
            identity = ((sample.group_id or sample.sample_id),sha256(json.dumps(dict(annotations),sort_keys=True).encode()).hexdigest())
            if identity not in self._units:
                if 'human_captions' in annotations:
                    objects = set()
                    for obj in annotations.get('objects', ()):
                        unit = self.normalizer.normalize(obj['label'])
                        if len(unit)==1:
                            objects.update(unit)
                    captions = [set(self.normalizer.normalize(c['caption'])) for c in annotations['human_captions']]
                    if not captions:
                        raise DatasetValidationError("COCO references require official human captions")
                    counts = Counter(w for caption in captions for w in caption)
                    proportions = {w:n/len(captions) for w,n in counts.items()}
                    scope = 'coco_official_object_and_human_caption_proxy'
                elif 'scene_category' in annotations:
                    objects = set()
                    label = annotations['scene_category'].lstrip('/').split('/',1)[-1].replace('_',' ').replace('/',' ')
                    proportions = {w:1.0 for w in self.normalizer.normalize(label)}
                    scope = 'sun_scene_label_only'
                else:
                    raise DatasetValidationError("No independent annotations for automatic reference construction")
                self._units[identity] = (objects, proportions, scope)
            objects, proportions, scope = self._units[identity]
            judgments, excluded = {}, Counter()
            for word in sorted(objects | set(proportions)):
                level = self.cefr.get_level(word)
                if level is None:
                    excluded['unknown_cefr'] += 1
                    continue
                if self.frequency.get_statistics(word) is None:
                    excluded['missing_frequency_resource_entry'] += 1
                    continue
                compatibility = max(0.0, 1.0-abs(level.ordinal-sample.target_level.ordinal)/2.0)
                judgments[word] = (2*float(word in objects)+proportions.get(word,0.0))*compatibility
            vocabulary = tuple(sorted((w for w,g in judgments.items() if g>0), key=lambda w:(-judgments[w],w)))
            output.append(replace(sample, reference_vocabulary=vocabulary, reference_relevance=judgments,
                annotation_status='ready', ground_truth={'type':scope,'version':'reference-v1',
                    'rule':'(2*object_presence+caption_fraction)*max(0,1-abs(cefr-target)/2)',
                    'resources_sha256':self.resources,'excluded':dict(excluded),
                    'claim_scope':'scene label retrieval only' if scope=='sun_scene_label_only' else 'annotation-derived vocabulary relevance proxy; not expert gold'}))
        return ExperimentDataset(dataset.metadata,tuple(output))


def import_human_judgments(dataset, path):
    """CSV image_id,target_level,candidate_word,relevance_score,annotator_id.

    Scale is [0,3]. Duplicate annotator/item judgments are errors. Multiple
    annotators use the same explicitly judged word panel for each image/level.
    Missing judgments are never replaced by zero. Only judged image/levels are
    imported; other reference samples remain unchanged. Record file provenance.
    """
    samples = {(s.group_id or s.sample_id,s.target_level.value):s for s in dataset.samples}
    groups = defaultdict(dict)
    normalizer = EnglishLexicalNormalizer()
    path = Path(path)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader = csv.DictReader(stream)
        columns = {'image_id','target_level','candidate_word','relevance_score','annotator_id'}
        if not reader.fieldnames or set(reader.fieldnames)!=columns or len(reader.fieldnames)!=5:
            raise DatasetValidationError('Human judgment CSV requires exact five named columns')
        for row in reader:
            if None in row or any(v is None or not v.strip() for v in row.values()):
                raise DatasetValidationError(f'Malformed judgment row {reader.line_num}')
            key=(row['image_id'].strip(),row['target_level'].strip())
            if key not in samples:
                raise DatasetValidationError(f'Foreign image/level: {key}')
            words=normalizer.normalize(row['candidate_word'])
            if len(words)!=1:
                raise DatasetValidationError('Judged candidate must normalize to one lexical word')
            try: score=float(row['relevance_score'])
            except ValueError as exc: raise DatasetValidationError('Invalid human relevance') from exc
            if not isfinite(score) or not 0<=score<=3:
                raise DatasetValidationError('Human relevance must be finite in [0,3]')
            item=(words[0],row['annotator_id'].strip())
            if item in groups[key]: raise DatasetValidationError('Duplicate annotator/item judgment')
            groups[key][item]=score
    if not groups: raise DatasetValidationError('Empty human judgment file')
    output=[]; pair_panels=defaultdict(list)
    for sample in dataset.samples:
        key=(sample.group_id or sample.sample_id,sample.target_level.value)
        if key not in groups:
            output.append(sample);continue
        records=groups[key]
        annotators=sorted({a for w,a in records});words=sorted({w for w,a in records})
        if any((word,annotator) not in records for word in words for annotator in annotators):
            raise DatasetValidationError('All annotators must judge the same word panel per image/level')
        for i,a in enumerate(annotators):
            for b in annotators[i+1:]:
                pair_panels[a,b].extend((records[w,a],records[w,b]) for w in words)
        relevance={w:mean(records[w,a] for a in annotators) for w in words}
        vocabulary=tuple(sorted((w for w,g in relevance.items() if g>0),key=lambda w:(-relevance[w],w)))
        output.append(replace(sample,reference_vocabulary=vocabulary,reference_relevance=relevance,
            annotation_status='ready',ground_truth={'type':'human_validated_subset','scale':[0,3],
                'aggregation':'arithmetic mean; no missing-value imputation','annotators':annotators,
                'judgments':[{'word':w,'annotator_id':a,'relevance':g} for (w,a),g in sorted(records.items())],
                'source_sha256':sha256(path.read_bytes()).hexdigest(),'judged_panel':words}))
    agreement=[]
    for (a,b),pairs in sorted(pair_panels.items()):
        x,y=zip(*pairs)
        # Ordinal ratings can be noninteger; report descriptive absolute agreement
        # and ordinal quadratic-weighted Cohen kappa only for integer 0..3 ratings.
        kappa=None
        if all(v.is_integer() for v in (*x,*y)):
            observed=mean(((u-v)/3)**2 for u,v in pairs)
            px,py=Counter(x),Counter(y);n=len(pairs)
            expected=sum(((u-v)/3)**2*px[u]*py[v]/n**2 for u in px for v in py)
            kappa=1-observed/expected if expected>0 else None
        agreement.append({'annotator_a':a,'annotator_b':b,'n_items':len(pairs),
                          'exact_agreement':mean(u==v for u,v in pairs),'mean_absolute_difference':mean(abs(u-v) for u,v in pairs),
                          'quadratic_weighted_cohen_kappa':kappa})
    return ExperimentDataset(dataset.metadata,tuple(output)), {'paired_agreement':agreement,
        'n_validated_image_levels':len(groups),'n_total_image_levels':len(dataset.samples),
        'limitations':'Agreement descriptive; kappa undefined for constant marginals or noninteger ratings'}
