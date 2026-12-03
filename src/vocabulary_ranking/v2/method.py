"""Bounded, image-dependent lexical expansion and caption syntax for method v2.

No annotation/reference input is accepted by either inference component. WordNet
first-sense synonyms and one immediate hypernym are hypotheses, not facts. All
expansions retain anchor/synset provenance; direct visual grounding is unchanged.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from ..models import VocabularyCandidate,SceneContext,ContextEvidence
from ..context.extraction import normalize_caption,UNCERTAIN
from ..vocabulary.normalization import STOPWORDS,SPECIAL_TOKENS,ENGLISH_WORD


@dataclass(frozen=True)
class V2Config:
    method_version: str = 'v2'
    generation_rule: str = 'v2-resource-compatible-base-plus-bounded-wordnet'
    nlp_model: str = 'en_core_web_sm'
    nlp_model_version: str = '3.8.0'
    wordnet_directory: str = '.cache/v2-nlp'
    wordnet_revision: str = '550b6625bcef1f2abff2ff770a5a0d272c9c6b2a'
    wordnet_sha256: str = 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
    max_candidates: int = 64
    max_expansions_per_anchor: int = 3
    max_synsets: int = 1
    include_immediate_hypernym: bool = True
    require_cefr: bool = True
    require_frequency: bool = True

    def __post_init__(self):
        if self.method_version!='v2':raise ValueError('Explicit v2 version required')
        for key in ('max_candidates','max_expansions_per_anchor','max_synsets'):
            value=getattr(self,key)
            if isinstance(value,bool) or not isinstance(value,int) or value<1:raise ValueError(f'{key} must be positive')
        for key in ('include_immediate_hypernym','require_cefr','require_frequency'):
            if not isinstance(getattr(self,key),bool):raise ValueError(f'{key} must be boolean')


@dataclass(frozen=True)
class LexicalToken:
    text: str
    lemma: str
    pos: str
    dep: str = ''
    head: str = ''


class SpacyEnglish:
    """Pinned local tagger/parser; no model download or fallback at inference."""
    def __init__(self,config=None):
        self.config=config or V2Config()
        try:
            import spacy
            self.nlp=spacy.load(self.config.nlp_model,disable=['ner'])
        except (ImportError,OSError) as exc:raise RuntimeError('Install v2 NLP dependencies and the pinned local English model; see docs/V2_DEVELOPMENT.md') from exc
        if self.nlp.meta['version']!=self.config.nlp_model_version:raise RuntimeError('spaCy model version mismatch')
        from ..datasets.holdout import file_sha
        model_root=Path(self.nlp.path)
        self.resource_metadata={'model':self.config.nlp_model,'version':self.config.nlp_model_version,
            'files_sha256':{str(p.relative_to(model_root)):file_sha(p) for p in sorted(model_root.rglob('*')) if p.is_file() and '__pycache__' not in str(p)}}

    @lru_cache(maxsize=8192)
    def parse(self,text):
        text=unicodedata.normalize('NFKC',text).casefold()
        text=SPECIAL_TOKENS.sub(' ',text)
        text=re.sub(r'https?://\S+|\b\S+@\S+',' ',text)
        return tuple(LexicalToken(t.text,t.lemma_.casefold(),t.pos_,t.dep_,t.head.lemma_.casefold()) for t in self.nlp(text))

    def normalize(self,text):
        if not isinstance(text,str):raise ValueError('Expected lexical text')
        return tuple(dict.fromkeys(t.lemma for t in self.parse(text) if ENGLISH_WORD.fullmatch(t.lemma)
            and t.lemma not in STOPWORDS and t.pos in {'NOUN','PROPN','VERB','ADJ','ADV'}))


class WordNetLexicon:
    """Princeton WordNet 3.0, pinned archive checksum, local access only.

    Scene: location lexname or room/building/geographical-area ancestors.
    Role: explicit person noun with occupation/kinship/sport/social-role ancestor;
    never infer a role from an action, uniform or detector label.
    """
    SCENE_ROOTS=frozenset({'room.n.01','building.n.01','geographical_area.n.01','location.n.01'})
    ROLE_ROOTS=frozenset({'worker.n.01','professional.n.01','leader.n.01','student.n.01','athlete.n.01','relative.n.01'})
    def __init__(self,config=None):
        self.config=config or V2Config()
        import json
        from ..datasets.holdout import file_sha
        root=Path(self.config.wordnet_directory).resolve()
        metadata=json.loads((root/'wordnet-source.json').read_text())
        if metadata['revision']!=self.config.wordnet_revision or metadata['sha256']!=self.config.wordnet_sha256 or file_sha(root/'corpora/wordnet.zip')!=self.config.wordnet_sha256:
            raise RuntimeError('WordNet pinned revision/checksum mismatch')
        import nltk
        # NLTK's version mapper consults the global English reader internally.
        # Constrain all lookups to the same verified local archive, never home.
        nltk.data.path=[str(root)]
        self.wn=nltk.corpus.wordnet
        self.wn.ensure_loaded()
        if str(root/'corpora/wordnet.zip') not in str(self.wn.root):
            raise RuntimeError('Another WordNet corpus was already loaded')
        if self.wn.get_version()!='3.0':raise RuntimeError('WordNet version mismatch')
        self.metadata={**metadata,'version':'3.0'}

    @lru_cache(maxsize=8192)
    def synsets(self,word,pos='NOUN'):
        return tuple(self.wn.synsets(word,pos={'NOUN':'n','PROPN':'n','VERB':'v','ADJ':'a'}.get(pos,'n'))[:self.config.max_synsets])

    def _ancestors(self,synset):
        return {synset.name()}|{s.name() for s in synset.closure(lambda s:s.hypernyms())}

    @lru_cache(maxsize=8192)
    def is_scene(self,word):
        return any(s.lexname()=='noun.location' or self._ancestors(s)&self.SCENE_ROOTS for s in self.synsets(word))

    @lru_cache(maxsize=8192)
    def is_role(self,word):
        return any(s.lexname()=='noun.person' and self._ancestors(s)&self.ROLE_ROOTS for s in self.synsets(word))

    @lru_cache(maxsize=8192)
    def expansions(self,word,pos):
        if pos not in ('NOUN','PROPN','VERB'):return ()
        output=[]
        for synset in self.synsets(word,pos):
            output.extend((lemma,synset.name(),'synonym') for lemma in sorted(synset.lemma_names()) if lemma.casefold()!=word)
            if self.config.include_immediate_hypernym:
                for hyper in sorted(synset.hypernyms(),key=lambda s:s.name())[:1]:
                    if hyper.lexname()!='noun.Tops':output.extend((lemma,hyper.name(),'immediate_hypernym') for lemma in sorted(hyper.lemma_names()))
        return tuple(output)


class V2ContextExtractor:
    """Affirmative-caption POS/ontology facts; detector facts stay separate.

    Roles name explicit caption roles only. Empty evidence stays empty; no
    invented scene/person role. Caption-derived fields all share caption origin.
    """
    def __init__(self,nlp,lexicon,config=None):self.nlp=nlp;self.lexicon=lexicon;self.config=config or V2Config()

    def extract(self,caption,objects):
        normalized=normalize_caption(caption.text);values={f:[] for f in ('scene_labels','actions','roles','attributes','related_concepts')};evidence=[]
        if normalized:evidence.append(ContextEvidence('caption',normalized,'caption',detail=f'v2; model={caption.model}; revision={caption.revision}',confidence=caption.confidence))
        for clause in re.split(r'[.!?;,]|\bbut\b',normalized):
            if UNCERTAIN.search(clause):continue
            for token in self.nlp.parse(clause):
                word=token.lemma
                if not ENGLISH_WORD.fullmatch(word) or word in STOPWORDS:continue
                categories=[]
                if token.pos=='VERB':categories.append('actions')
                if token.pos=='ADJ' and token.dep in ('amod','acomp','ROOT','conj','attr'):categories.append('attributes')
                if token.pos in ('NOUN','PROPN'):
                    categories.append('related_concepts')
                    if self.lexicon.is_scene(word):categories.append('scene_labels')
                    if self.lexicon.is_role(word):categories.append('roles')
                for field in categories:
                    if word not in values[field]:values[field].append(word)
                    evidence.append(ContextEvidence(field,word,'derived_context',detail=f'caption_syntax_wordnet_v2; token={token.text}; pos={token.pos}; dep={token.dep}; head={token.head}; clause={clause.strip()}'))
        for i,obj in enumerate(objects):
            # Physical labels retained only as related detector evidence.
            label=normalize_caption(obj.label)
            if label not in values['related_concepts']:values['related_concepts'].append(label)
            evidence.append(ContextEvidence('related_concepts',label,'detector',detail=f'v2 physical object; instance={i}',confidence=obj.confidence))
        return SceneContext(**{k:tuple(v) for k,v in values.items()},caption=normalized or None,provenance=tuple(evidence))


class V2CandidateGenerator:
    """Generate from detector/caption/context only; references are not an input.

    Image-derived v1 forms are preserved for lexical-resource compatibility.
    New additions use existing lookup keys, never fabricated CEFR/frequency.
    Base evidence is retained before expansions; max count caps explosion, with
    deterministic truncation. Unknown resource words can still anchor expansions.
    Multiword expansions are retained as metadata, not decomposed into claims.
    """
    def __init__(self,nlp,lexicon,cefr,frequency,config=None):
        self.nlp=nlp;self.lexicon=lexicon;self.cefr=cefr;self.frequency=frequency;self.config=config or V2Config()

    def generate(self,objects,context):
        if not isinstance(context,SceneContext):raise ValueError('Expected SceneContext')
        entries={};anchors=[];phrases=[]
        # Preserve image-dependent v1 lexical-resource forms as the base. This
        # is normalization compatibility, never insertion of reference words.
        from ..vocabulary.generator import VocabularyCandidateGenerator
        from ..context.extraction import RuleBasedContextExtractor
        from ..context.captioning import CaptionResult
        legacy_context=RuleBasedContextExtractor().extract(CaptionResult(context.caption or '', 'available image caption', 'unchanged evidence'),objects)
        legacy=VocabularyCandidateGenerator().generate(objects,legacy_context)
        for candidate in legacy:
            sources=tuple(dict.fromkeys('detector' if source=='object' else 'caption_lexical' if source=='caption' else 'legacy_context_'+source for source in candidate.sources))
            entries[candidate.word]={'sources':list(sources),'evidence':[{'source':'resource_compatible_v1_normalization','original_units':candidate.metadata.get('original_units',())}]}
            phrases.extend(candidate.metadata.get('multiword_expressions',()))
        def add(word,source,detail):
            if not ENGLISH_WORD.fullmatch(word) or word in STOPWORDS:return False
            if self.config.require_cefr and self.cefr.get_level(word) is None:return False
            if self.config.require_frequency and self.frequency.get_statistics(word) is None:return False
            entry=entries.setdefault(word,{'sources':[],'evidence':[]})
            if source not in entry['sources']:entry['sources'].append(source)
            if detail not in entry['evidence']:entry['evidence'].append(detail)
            return True
        for obj in objects:
            parsed=self.nlp.parse(obj.label)
            unit=self.nlp.normalize(obj.label)
            for token in parsed:
                if token.pos in ('NOUN','PROPN','ADJ'):
                    add(token.lemma,'detector',{'unit':obj.label,'pos':token.pos})
                    if len(unit)==1:anchors.append((token.lemma,token.pos,'detector'))
            if len(unit)>1:
                phrases.append(obj.label);anchors.append(('_'.join(unit),'NOUN','detector_compound'))
        for clause in re.split(r'[.!?;,]|\bbut\b',context.caption or ''):
            if UNCERTAIN.search(clause):continue
            for token in self.nlp.parse(clause):
                source={'NOUN':'caption_noun','PROPN':'caption_noun','VERB':'caption_verb','ADJ':'caption_adjective'}.get(token.pos)
                if source:
                    add(token.lemma,source,{'unit':clause.strip(),'token':token.text,'pos':token.pos});anchors.append((token.lemma,token.pos,source))
        for field in ('scene_labels','actions','roles','attributes','related_concepts'):
            for unit in getattr(context,field):
                for word in self.nlp.normalize(unit):add(word,'context_'+field,{'unit':unit,'field':field})
        base_count=len(entries);expanded_pairs=set()
        anchor_sources={}
        for word,pos,source in anchors:
            sources=anchor_sources.setdefault((word,pos),[])
            if source not in sources:sources.append(source)
        for (word,pos),sources in anchor_sources.items():
            source=sources[0]
            accepted=0
            for expansion,synset,relation in self.lexicon.expansions(word,pos):
                if accepted>=self.config.max_expansions_per_anchor:break
                if '_' in expansion or ' ' in expansion:
                    phrases.append(expansion.replace('_',' '));continue
                expanded=self.nlp.normalize(expansion)
                if len(expanded)!=1 or expanded[0]==word or (word,expanded[0]) in expanded_pairs:continue
                if add(expanded[0],'lexical_expansion',{'anchor':word,'anchor_source':source,'anchor_sources':tuple(sources),'synset':synset,'relation':relation,'source':'Princeton WordNet 3.0; first configured sense; sense uncertain'}):
                    accepted+=1;expanded_pairs.add((word,expanded[0]))
        words=list(entries)[:self.config.max_candidates]
        return [VocabularyCandidate(word,tuple(entries[word]['sources']),{'method_version':'v2','evidence':tuple(entries[word]['evidence']),
            'multiword_expressions':tuple(dict.fromkeys(phrases)),'uncapped_candidate_count':len(entries),'base_candidate_count':base_count,
            'truncated':len(entries)>len(words)}) for word in words]


def build_pipeline(base_config,config=None,*,nlp=None,lexicon=None):
    """Explicit v2 injection; v1 ExperimentConfig.build_pipeline is unchanged."""
    from ..context.analyzer import CaptionContextAnalyzer
    config=config or V2Config();nlp=nlp or SpacyEnglish(config);lexicon=lexicon or WordNetLexicon(config)
    pipeline=base_config.build_pipeline()
    pipeline.context_analyzer=CaptionContextAnalyzer(backend=pipeline.context_analyzer.backend,extractor=V2ContextExtractor(nlp,lexicon,config))
    pipeline.generator=V2CandidateGenerator(nlp,lexicon,pipeline.scorer.cefr.provider,pipeline.scorer.educational.provider,config)
    pipeline.scorer.visual.normalizer=nlp;pipeline.scorer.contextual.normalizer=nlp
    from dataclasses import fields
    wrapped=V2VocabularyRankingPipeline(**{f.name:getattr(pipeline,f.name) for f in fields(pipeline)})
    wrapped.method_config=config
    wrapped.linguistic_resources={'nlp':getattr(nlp,'resource_metadata',{}),'wordnet':getattr(lexicon,'metadata',{})}
    return wrapped


from ..pipeline.service import VocabularyRankingPipeline


class V2VocabularyRankingPipeline(VocabularyRankingPipeline):
    """Version-tagged public output; unchanged ranking formulas and weights."""
    def rank_vocabulary(self,*args,**kwargs):
        from dataclasses import asdict,replace
        result=super().rank_vocabulary(*args,**kwargs)
        return replace(result,configurations={**result.configurations,'method_version':'v2',
            'v2_method':asdict(self.method_config),'linguistic_resources':self.linguistic_resources})
