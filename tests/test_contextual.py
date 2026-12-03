from dataclasses import asdict
from pathlib import Path

import pytest

from vocabulary_ranking.config import ContextualSuitabilityConfig, ContextualSuitabilityWeights
from vocabulary_ranking.context.captioning import CaptionResult
from vocabulary_ranking.context.extraction import RuleBasedContextExtractor
from vocabulary_ranking.criteria.contextual import ContextualSuitabilityScorer
from vocabulary_ranking.models import CEFRLevel, ContextEvidence, DetectedObject, SceneContext, VocabularyCandidate


def obj(label="cup", confidence=0.9):
    return DetectedObject(label, confidence, (0.2, 0.2, 0.8, 0.8), 0.36)


def evaluate(word, context, objects=()):
    return ContextualSuitabilityScorer().evaluate(VocabularyCandidate(word), objects, context)


def test_direct_object_with_multiple_evidence_sources():
    context = SceneContext(scene_labels=("cup",), caption="a cup in a kitchen",
                           related_concepts=("kitchen",))
    result = evaluate("cup", context, [obj()])
    assert result.final_score > 0.8
    assert result.sub_scores.direct_object == 0.9
    assert result.sub_scores.caption == result.sub_scores.scene == 1
    assert result.sub_scores.independent_sources == 0.5
    assert result.sub_scores.description == 1
    assert result.independent_origins == ("caption", "detector")


def test_caption_supported_action():
    context = SceneContext(actions=("cooking",), scene_labels=("kitchen",), caption="a person is cooking in a kitchen")
    result = evaluate("cook", context)
    assert result.sub_scores.action == result.sub_scores.grounding == 1
    assert result.sub_scores.direct_object == 0
    assert result.sub_scores.caption == 1
    assert result.final_score >= 0.65
    assert result.independent_origins == ("caption",)


def test_scene_only_and_weak_related_concept():
    scene = evaluate("kitchen", SceneContext(scene_labels=("kitchen",)))
    weak = evaluate("kitchen", SceneContext(related_concepts=("kitchen",)))
    assert scene.final_score == pytest.approx(0.2)
    assert weak.final_score == pytest.approx(0.1)
    assert scene.final_score > weak.final_score > 0
    assert weak.sub_scores.independent_sources == 0


def test_unsupported_despite_declared_candidate_sources():
    candidate = VocabularyCandidate("abstraction", ("object", "caption", "scene"))
    result = ContextualSuitabilityScorer().evaluate(candidate, [obj()], SceneContext(caption="a cup in a kitchen"))
    assert result.final_score == 0
    assert all(v == 0 for v in asdict(result.sub_scores).values())


def test_weak_caption_only_term():
    result = evaluate("abstraction", SceneContext(caption="abstraction"))
    assert result.final_score == 0.25
    assert result.sub_scores.description == 0


def test_repeated_sources_and_derived_caption_do_not_inflate_independence():
    objects = [obj("person"), obj("person")]
    context = RuleBasedContextExtractor().extract(CaptionResult("a person is cooking in a kitchen", "fake", "revision"), objects)
    action = evaluate("cook", context, objects)
    assert action.independent_origins == ("caption",)
    assert action.sub_scores.independent_sources == 0
    person = evaluate("person", context, objects)
    assert person.independent_origins == ("caption", "detector")
    context_with_duplicates = SceneContext(**{**context.__dict__, "provenance": context.provenance*3})
    assert evaluate("person", context_with_duplicates, objects) == person


def test_structured_provenance_cannot_ground_unlisted_concept():
    context = SceneContext(provenance=(ContextEvidence("actions", "cook", "caption"),))
    assert evaluate("cook", context).final_score == 0


def test_unattributed_derivation_not_assumed_independent():
    context = SceneContext(related_concepts=("cup",), caption="a cup", provenance=(
        ContextEvidence("related_concepts", "cup", "derived_context", detail="unidentified rule"),))
    assert evaluate("cup", context).independent_origins == ("caption",)


@pytest.mark.parametrize("text", ["there is no cup", "maybe a cup", "there isn't a cup"])
def test_negative_uncertain_caption(text):
    assert evaluate("cup", SceneContext(caption=text)).final_score == 0


def test_no_partial_multiword_object_match():
    assert evaluate("dog", SceneContext(), [obj("hot dog")]).final_score == 0


def test_role_and_attribute_breakdown():
    role = evaluate("waiter", SceneContext(roles=("waiter",), caption="a waiter"))
    attribute = evaluate("red", SceneContext(attributes=("red",), caption="a red cup"))
    assert role.sub_scores.role == attribute.sub_scores.attribute == 1
    assert role.sub_scores.grounding == attribute.sub_scores.grounding == 1


def test_deterministic_result():
    scorer = ContextualSuitabilityScorer()
    candidate = VocabularyCandidate("cup")
    context = SceneContext(caption="a cup", related_concepts=("cup",))
    assert scorer.evaluate(candidate, [obj()], context) == scorer.evaluate(candidate, [obj()], context)


@pytest.mark.parametrize("confidence", [0, 0.2, 1])
@pytest.mark.parametrize("word", ["cup", "cook", "kitchen", "abstraction"])
def test_bounds(confidence, word):
    result = evaluate(word, SceneContext(scene_labels=("kitchen",), actions=("cook",),
                     caption="a person is cooking in a kitchen with a cup", related_concepts=("cup",)), [obj(confidence=confidence)])
    assert 0 <= result.final_score <= 1
    assert all(0 <= v <= 1 for v in asdict(result.sub_scores).values())


def test_weight_ablation():
    scorer = ContextualSuitabilityScorer(ContextualSuitabilityConfig(
        weights=ContextualSuitabilityWeights(grounding=0, caption=1, scene=0, independent_sources=0, description=0)))
    candidate = VocabularyCandidate("cup")
    assert scorer.evaluate(candidate, [obj()], SceneContext()).final_score == 0
    assert scorer.evaluate(candidate, [], SceneContext(caption="a cup")).final_score == 1


def test_criterion_interface():
    scorer = ContextualSuitabilityScorer()
    candidate = VocabularyCandidate("cup")
    context = SceneContext(caption="a cup")
    assert scorer.score(candidate, object(), [obj()], context, CEFRLevel.A1) == scorer.evaluate(candidate, [obj()], context).final_score


def test_config_file():
    assert ContextualSuitabilityConfig.from_json(Path(__file__).parents[1]/"configs/contextual_suitability.json") == ContextualSuitabilityConfig()


@pytest.mark.parametrize("kwargs", [{"caption": -1}, {"scene": 1}, {"grounding": float("nan")}, {"description": True}])
def test_invalid_weights(kwargs):
    with pytest.raises(ValueError):
        ContextualSuitabilityWeights(**kwargs)


@pytest.mark.parametrize("kwargs", [{"related_concept_strength": -1}, {"related_concept_strength": 2},
    {"corroboration_scale": 0}, {"corroboration_scale": float("inf")}, {"weights": None}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ContextualSuitabilityConfig(**kwargs)
