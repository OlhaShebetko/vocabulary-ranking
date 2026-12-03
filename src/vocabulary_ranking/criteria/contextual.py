"""Evidence-grounded learnability proxy, independent of image/text CLIP similarity."""
from collections.abc import Sequence
from dataclasses import dataclass
import re

from ..config import ContextualSuitabilityConfig
from ..context.extraction import UNCERTAIN, normalize_caption
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate
from ..vocabulary.normalization import EnglishLexicalNormalizer, LexicalNormalizer


@dataclass(frozen=True)
class ContextualSubScores:
    direct_object: float = 0.0
    action: float = 0.0
    role: float = 0.0
    attribute: float = 0.0
    grounding: float = 0.0
    caption: float = 0.0
    scene: float = 0.0
    independent_sources: float = 0.0
    description: float = 0.0


@dataclass(frozen=True)
class ContextualSuitabilityResult:
    word: str
    final_score: float
    sub_scores: ContextualSubScores
    independent_origins: tuple[str, ...]
    matched_categories: tuple[str, ...]
    supporting_caption_clauses: tuple[str, ...]


class ContextualSuitabilityScorer:
    r"""Composite grounding evidence for understanding a word from this scene.

    d=max matching object confidence, a/r/t=binary action/role/attribute
    membership; g=max(d,a,r,t) represents an object OR contextual property.
    c=1 for an affirmative caption clause mentioning the candidate lemma,
    else 0. s=max(scene_membership, rho*related_concept_membership), rho∈[0,1].

    For n distinct known evidence origins, let m=max(n-1,0) and
    q=m/(m+tau), tau>0. A single origin has no corroboration bonus. Caption
    and its derived_context facts share one origin; repeated instances and
    source tags do not create independence. Unattributed structured facts
    establish membership but no independent origin. Independence here means
    distinct known producing channels, not statistical independence.

    h=max clause lexical precision: |(T_clause\{w}) ∩ A| / |T_clause\{w}|,
    where A contains normalized object and structured context anchors other
    than w. Empty denominator gives 0. Only affirmative clauses mentioning w
    are considered. This is lexical description support, not synonym inference
    or image CLIP similarity. It measures additional scene anchors that can
    make a caption mention interpretable; it never creates support on its own.

    C_ctx = b_g*g + b_c*c + b_s*s + b_q*q + b_h*h,
    b_i>=0, sum b_i=1. All components and the final value are in [0,1].
    g uses max to avoid penalizing actions merely for not being object labels.
    Correlated components are deliberately evidence features, not independent
    probabilities. Weights/rho/tau are experiment parameters, not word scores.
    No-support candidates have C_ctx=0 even with arbitrary candidate.sources.
    Image pixels are not re-encoded; evidence derives from I's objects/context.
    This baseline is a learnability proxy, not a measured learning outcome.
    """

    def __init__(self, config: ContextualSuitabilityConfig | None = None, *,
                 normalizer: LexicalNormalizer | None = None) -> None:
        self.config = config if config is not None else ContextualSuitabilityConfig()
        self.normalizer = normalizer if normalizer is not None else EnglishLexicalNormalizer()

    def evaluate(self, candidate: VocabularyCandidate, objects: Sequence[DetectedObject],
                 context: SceneContext) -> ContextualSuitabilityResult:
        lemma = self.normalizer.normalize(candidate.word)
        empty = ContextualSuitabilityResult(candidate.word, 0.0, ContextualSubScores(), (), (), ())
        if len(lemma) != 1:
            return empty
        word = lemma[0]
        # Exact complete lexical units avoid grounding 'dog' with 'hot dog'.
        matches = [obj for obj in objects if self.normalizer.normalize(obj.label) == lemma]
        direct = max((obj.confidence for obj in matches), default=0.0)
        fields = ("scene_labels", "actions", "roles", "attributes", "related_concepts")
        supported = {field: any(self.normalizer.normalize(value) == lemma for value in getattr(context, field))
                     for field in fields}
        clauses = re.split(r"[.!?;,]|\bbut\b", normalize_caption(context.caption or ""))
        caption_clauses = tuple(clause.strip() for clause in clauses
            if not UNCERTAIN.search(clause) and word in self.normalizer.normalize(clause))
        caption_score = float(bool(caption_clauses))
        origins = set()
        if direct > 0:
            origins.add("detector")
        if caption_clauses:
            origins.add("caption")
        for evidence in context.provenance:
            if evidence.category not in supported or not supported[evidence.category]:
                continue
            if self.normalizer.normalize(evidence.value) != lemma:
                continue
            if evidence.source == "caption":
                origins.add("caption")
            elif evidence.source == "derived_context":
                # The current analyzer derives every context rule from caption.
                # Unknown derivations are not assumed independent.
                if "caption_rules" in evidence.detail:
                    origins.add("caption")
            elif evidence.source == "detector" and direct > 0:
                origins.add("detector")
        anchors = set()
        for text in [obj.label for obj in objects] + [text for field in fields for text in getattr(context, field)]:
            anchors.update(self.normalizer.normalize(text))
        anchors.discard(word)
        description = 0.0
        for clause in caption_clauses:
            tokens = set(self.normalizer.normalize(clause)) - {word}
            if tokens:
                description = max(description, len(tokens & anchors) / len(tokens))
        corroboration = max(len(origins)-1, 0)
        scores = ContextualSubScores(
            direct_object=direct, action=float(supported["actions"]),
            role=float(supported["roles"]), attribute=float(supported["attributes"]),
            grounding=max(direct, float(any(supported[f] for f in ("actions", "roles", "attributes")))),
            caption=caption_score,
            scene=max(float(supported["scene_labels"]),
                      self.config.related_concept_strength * float(supported["related_concepts"])),
            independent_sources=corroboration / (corroboration + self.config.corroboration_scale),
            description=description,
        )
        total = sum(getattr(scores, field) * getattr(self.config.weights, field)
                    for field in ("grounding", "caption", "scene", "independent_sources", "description"))
        return ContextualSuitabilityResult(candidate.word, min(1.0, max(0.0, total)), scores,
            tuple(sorted(origins)), tuple(field for field in fields if supported[field]), caption_clauses)

    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext, target_level: CEFRLevel) -> float:
        """Criterion scalar adapter; evaluate() retains the explanation breakdown."""
        return self.evaluate(candidate, objects, context).final_score
