"""v2 opt-in behavior and development gates; synthetic evidence only."""
import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from vocabulary_ranking.v2.method import V2Config,V2CandidateGenerator,V2ContextExtractor,LexicalToken,build_pipeline
from vocabulary_ranking.v2.development import DevelopmentGate,compare,load_development
from vocabulary_ranking.context.extraction import RuleBasedContextExtractor
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.vocabulary.generator import VocabularyCandidateGenerator
from vocabulary_ranking.models import DetectedObject,SceneContext,VocabularyCandidate
from vocabulary_ranking.datasets.schema import (DatasetMetadata,ExperimentDataset,ExperimentSample,DatasetPartition,
    DataLeakageError,DatasetRole,Split)
from vocabulary_ranking.datasets.research import ExperimentConfig
from vocabulary_ranking.datasets.holdout import file_sha
from PIL import Image


class FakeNLP:
    resource_metadata={'model':'synthetic NLP'}
    def parse(self,text):
        result=[]
        for raw in text.lower().replace('.','').replace(',','').split():
            lemma={'dogs':'dog','running':'run','cooking':'cook'}.get(raw,raw)
            pos='VERB' if lemma in ('run','cook') else 'ADJ' if lemma=='red' else 'NOUN'
            result.append(LexicalToken(raw,lemma,pos,'amod' if pos=='ADJ' else 'ROOT'))
        return tuple(result)
    def normalize(self,text):return tuple(dict.fromkeys(t.lemma for t in self.parse(text)))


class FakeLexicon:
    metadata={'version':'synthetic WordNet'}
    def expansions(self,word,pos):return (('canine','dog.n.01','synonym'),('animal','animal.n.01','immediate_hypernym')) if word=='dog' else ()
    def is_scene(self,word):return word=='kitchen'
    def is_role(self,word):return word=='chef'


class Resources:
    def get_level(self,word):return 'A2' if word in {'dog','run','red','kitchen','chef','cook','animal','canine'} else None
    def get_statistics(self,word):return SimpleNamespace(frequency=1) if self.get_level(word) else None


def generator(config=None):return V2CandidateGenerator(FakeNLP(),FakeLexicon(),Resources(),Resources(),config)


def test_determinism_dedup_pos_and_expansion_provenance():
    objects=[DetectedObject('dog',.9,(0,0,1,1),.3)]
    context=SceneContext(caption='Dogs running red kitchen dog.')
    first=generator().generate(objects,context)
    assert first==generator().generate(objects,context)
    words={c.word:c for c in first}
    assert set(words)=={'dog','run','red','kitchen','canine','animal'}
    assert {'detector','caption_noun','caption_lexical'}<=set(words['dog'].sources)
    assert 'caption_verb' in words['run'].sources
    assert 'caption_adjective' in words['red'].sources
    assert words['canine'].metadata['evidence'][0]['anchor']=='dog'
    assert words['canine'].metadata['evidence'][0]['synset']=='dog.n.01'


def test_candidate_cap_resources_and_no_reference_input():
    output=generator(V2Config(max_candidates=2)).generate([],SceneContext(caption='dog run missing'))
    assert len(output)==2 and all(c.metadata['truncated'] for c in output)
    assert 'missing' not in [c.word for c in output]
    with pytest.raises(TypeError):generator().generate([],SceneContext(),reference_vocabulary=['hidden'])
    with pytest.raises(ValueError):V2Config(max_candidates=0)


def test_structured_context_and_distinct_evidence_sources():
    objects=[DetectedObject('dog',.8,(0,0,1,1),.3)]
    context=V2ContextExtractor(FakeNLP(),FakeLexicon()).extract(CaptionResult('chef cooking red kitchen','model','commit'),objects)
    assert context.scene_labels==('kitchen',) and context.actions==('cook',)
    assert context.roles==('chef',) and context.attributes==('red',)
    assert 'dog' not in context.scene_labels+context.roles+context.actions+context.attributes
    assert any(e.source=='detector' and e.category=='related_concepts' for e in context.provenance)
    assert all(e.source=='derived_context' for e in context.provenance if e.category in {'actions','roles','attributes','scene_labels'})


def test_empty_uncertain_and_no_role_inference_from_action():
    extractor=V2ContextExtractor(FakeNLP(),FakeLexicon())
    assert extractor.extract(CaptionResult('','model','commit'),[])==SceneContext()
    assert generator().generate([],SceneContext())==[]
    context=extractor.extract(CaptionResult('dog cooking','model','commit'),[])
    assert context.actions==('cook',) and not context.roles
    context=extractor.extract(CaptionResult('maybe chef cooking','model','commit'),[])
    assert not context.actions and not context.roles


def test_v1_defaults_unchanged():
    caption=CaptionResult('a chef cooking red food in a kitchen','model','commit')
    original=RuleBasedContextExtractor().extract(caption,[])
    assert original.roles==() and original.actions==() and original.attributes==('red',)
    assert isinstance(VocabularyCandidateGenerator().normalizer,__import__('vocabulary_ranking.vocabulary.normalization',fromlist=['EnglishLexicalNormalizer']).EnglishLexicalNormalizer)
    assert generator().generate([],SceneContext(caption='dog'))
    assert RuleBasedContextExtractor().extract(caption,[])==original


@pytest.fixture
def dev(tmp_path):
    image=tmp_path/'development.png';Image.new('RGB',(3,2),'red').save(image)
    samples=tuple(ExperimentSample('development_'+level,image,level,('dog','animal'),{'dog':2,'animal':1},
        group_id='development',image_sha256=file_sha(image)) for level in ('A2','B1','B2'))
    data=ExperimentDataset(DatasetMetadata('Dataset A','v1','development_source','synthetic',3),samples)
    return DatasetPartition(data,Split.DEVELOPMENT,samples)


def test_gate_rejects_test_roles_and_foreign_images(dev,tmp_path):
    gate=DevelopmentGate(dev)
    with pytest.raises(DataLeakageError):DevelopmentGate(DatasetPartition(dev.dataset,Split.INTERNAL_TEST,dev.samples))
    for role,split in ((DatasetRole.EXTERNAL_TEST,Split.CROSS_DOMAIN_TEST),(DatasetRole.FINAL_BLIND_HOLDOUT,Split.FINAL_BLIND_HOLDOUT)):
        data=replace(dev.dataset,metadata=replace(dev.dataset.metadata,dataset_role=role))
        with pytest.raises(DataLeakageError):DevelopmentGate(DatasetPartition(data,split,data.samples))
    other=tmp_path/'test.png';Image.new('RGB',(3,2),'blue').save(other)
    foreign=replace(dev.samples[0],image=other,image_sha256=file_sha(other))
    with pytest.raises(DataLeakageError):gate.check(foreign)


def test_loader_discards_internal_canary_without_validation(tmp_path,monkeypatch):
    pytest.importorskip('ijson')
    from vocabulary_ranking.datasets.holdout import plain
    image=tmp_path/'dev.png';Image.new('RGB',(3,2),'red').save(image)
    samples=[plain(ExperimentSample('dev_'+level,image,level,(),{},group_id='dev')) for level in ('A2','B1','B2')]
    # Missing test image/invalid relevance would fail if accidentally validated.
    samples.append({'sample_id':'internal_B1','image':'SHOULD_NOT_OPEN','reference_relevance':'DO_NOT_INSPECT'})
    metadata={'dataset_name':'Dataset A','dataset_version':'1','dataset_role':'development_source','source':'synthetic','number_of_samples':4}
    data=tmp_path/'dataset_a.json';data.write_text(json.dumps({'metadata':metadata,'samples':samples}))
    split=tmp_path/'split.json';split.write_text(json.dumps({'dataset_name':'Dataset A','development':['dev_'+l for l in ('A2','B1','B2')],'internal_test':['internal_B1']}))
    assert len(load_development(data,split).samples)==3
    with pytest.raises(DataLeakageError):load_development(tmp_path/'dataset_b.json',split)
    with pytest.raises(DataLeakageError):load_development(tmp_path/'final_holdout_v2/final_holdout.json',split)


def test_comparison_synthetic_no_outcome_access_and_atomic_resume(dev,tmp_path,monkeypatch):
    from vocabulary_ranking.datasets.holdout import plain
    cefr=tmp_path/'cefr.csv';cefr.write_text('word,cefr\ndog,A2\n')
    freq=tmp_path/'frequency.csv';freq.write_text('word,frequency\ndog,2\n')
    base=ExperimentConfig(cefr,freq)
    semantic=Mock();semantic.score_batch.side_effect=lambda c,i:[.6]*len(c)
    pipe=SimpleNamespace(detector=SimpleNamespace(detect=Mock(return_value=[])),
        context_analyzer=SimpleNamespace(backend=SimpleNamespace(generate=Mock(return_value=CaptionResult('dog running','mock','commit')))),
        scorer=SimpleNamespace(cefr=SimpleNamespace(provider=Resources()),educational=SimpleNamespace(provider=Resources()),
            visual=__import__('vocabulary_ranking.criteria.visual',fromlist=['VisualRelevanceScorer']).VisualRelevanceScorer(),
            contextual=__import__('vocabulary_ranking.criteria.contextual',fromlist=['ContextualSuitabilityScorer']).ContextualSuitabilityScorer(),semantic=semantic))
    monkeypatch.setattr('vocabulary_ranking.inference.runtime.pipeline_inference_metadata',lambda _: {'models':'synthetic'})
    dataset=tmp_path/'dataset_a.json';dataset.write_text('{}');split=tmp_path/'split.json';split.write_text('{}')
    config={'output_dir':str(tmp_path/'results'),'development_images':1,'random_seed':42,'dataset_a':str(dataset),'split_manifest':str(split),'v2':plain(V2Config())}
    result=compare(dev,config,base,pipeline=pipe,nlp=FakeNLP(),lexicon=FakeLexicon(),progress=lambda _:None)
    assert result['images_analyzed']==1 and result['image_levels_analyzed']==3
    assert result['weights_unchanged']==base.weights.as_dict()
    assert not result['ranking_metrics_computed'] and result['no_heldout_access']
    # Resume after interruption: remove final diagnostic marker, retain completed evidence.
    (tmp_path/'results/development_diagnostics.json').unlink()
    result=compare(dev,config,base,pipeline=pipe,nlp=FakeNLP(),lexicon=FakeLexicon(),progress=lambda _:None)
    assert result['evidence_reused']==1 and pipe.detector.detect.call_count==1
    assert pipe.context_analyzer.backend.generate.call_count==1
    assert semantic.score_batch.call_count==1
    # Matched-pool postprocessing reuses the same evidence, never a vision model.
    specification=importlib.util.spec_from_file_location('v2_common_context',Path('scripts/compare_v2_common_context.py'))
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    monkeypatch.setattr(module,'load_development',lambda *_:dev)
    monkeypatch.setattr(module,'SpacyEnglish',lambda *_:FakeNLP())
    monkeypatch.setattr(module,'WordNetLexicon',lambda *_:FakeLexicon())
    common_config={**config,'base':base.to_dict(),'method_version':'v2','phase':'development'}
    filename=tmp_path/'comparison.json';filename.write_text(json.dumps(common_config))
    monkeypatch.setattr('sys.argv',['compare_v2_common_context.py','--config',str(filename)])
    module.main()
    common=json.loads((tmp_path/'results/context_common_candidate_comparison.json').read_text())
    assert common['no_reference_input']
    assert len({r['context_scores']['n'] for r in common['rows']})==1
    assert semantic.score_batch.call_count==1 and pipe.detector.detect.call_count==1


@pytest.mark.skipif(importlib.util.find_spec('spacy') is None or
                   importlib.util.find_spec('en_core_web_sm') is None or
                   not Path('.cache/v2-nlp/corpora/wordnet.zip').is_file(),
                   reason='optional pinned local v2 NLP resources')
def test_real_local_nlp_lemmas_roles_and_no_vision_models():
    from vocabulary_ranking.v2.method import SpacyEnglish,WordNetLexicon
    nlp=SpacyEnglish();lex=WordNetLexicon()
    assert nlp.normalize('A chef is cooking and playing.')==('chef','cook','play')
    context=V2ContextExtractor(nlp,lex).extract(CaptionResult('A chef is cooking tasty food in a crowded kitchen.','fixture','fixed'),[])
    assert context.scene_labels==('kitchen',) and context.roles==('chef',)
    assert context.actions==('cook',) and context.attributes==('tasty','crowded')


def test_resource_compatible_base_does_not_drop_image_derived_v1_candidates():
    context=SceneContext(caption='a dog is running in a red kitchen')
    legacy_context=RuleBasedContextExtractor().extract(CaptionResult(context.caption,'fixture','fixed'),[])
    v1={c.word for c in VocabularyCandidateGenerator().generate([],legacy_context)}
    v2={c.word for c in generator().generate([],context)}
    assert v1<=v2


def test_expansion_budget_is_per_lexical_anchor_not_per_source():
    lex=FakeLexicon();lex.expansions=lambda w,p: tuple((x,'dog.n.01','synonym') for x in ('canine','animal','kitchen','chef','cook')) if w=='dog' else ()
    gen=V2CandidateGenerator(FakeNLP(),lex,Resources(),Resources(),V2Config(max_expansions_per_anchor=2))
    candidates=gen.generate([DetectedObject('dog',.9,(0,0,1,1),.3)],SceneContext(caption='dog dog'))
    assert len([c for c in candidates if 'lexical_expansion' in c.sources])==2


def test_comparison_rejects_heldout_before_model_or_output_access(dev,tmp_path):
    pipe=Mock()
    for role,split in ((DatasetRole.DEVELOPMENT_SOURCE,Split.INTERNAL_TEST),
                       (DatasetRole.EXTERNAL_TEST,Split.CROSS_DOMAIN_TEST),
                       (DatasetRole.FINAL_BLIND_HOLDOUT,Split.FINAL_BLIND_HOLDOUT)):
        dataset=replace(dev.dataset,metadata=replace(dev.dataset.metadata,dataset_role=role))
        partition=DatasetPartition(dataset,split,dataset.samples)
        with pytest.raises(DataLeakageError):
            compare(partition,{},None,pipeline=pipe)
    assert not pipe.mock_calls


def test_invalid_worker_fails_before_model_loading(dev):
    pipe=Mock()
    for worker in ((2,2),(-1,2),(0,0),(True,2)):
        with pytest.raises(ValueError,match='Worker'):
            compare(dev,{'_worker':worker},None,pipeline=pipe)
    assert not pipe.mock_calls


def test_opt_in_pipeline_is_separate_from_default_and_preserves_weights(tmp_path):
    from vocabulary_ranking.v2.method import V2VocabularyRankingPipeline
    cefr=tmp_path/'cefr.csv';cefr.write_text('word,cefr\ndog,A2\n')
    frequency=tmp_path/'frequency.csv';frequency.write_text('word,frequency\ndog,2\n')
    base=ExperimentConfig(cefr,frequency)
    v2=build_pipeline(base,nlp=FakeNLP(),lexicon=FakeLexicon())
    v1=base.build_pipeline()
    assert isinstance(v2,V2VocabularyRankingPipeline)
    assert isinstance(v2.generator,V2CandidateGenerator)
    assert type(v1.generator) is VocabularyCandidateGenerator
    assert type(v1.context_analyzer.extractor) is RuleBasedContextExtractor
    assert v2.weights==v1.weights==base.weights
    assert v2.scorer.visual.config==v1.scorer.visual.config
    assert v2.scorer.contextual.config==v1.scorer.contextual.config
    assert v2.method_config.method_version=='v2'
