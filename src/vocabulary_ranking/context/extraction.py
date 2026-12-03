"""Conservative, deterministic caption rules; no role inference from objects."""
from collections.abc import Sequence
import re
import unicodedata

from ..models import ContextEvidence, DetectedObject, SceneContext
from .captioning import CaptionResult, InvalidCaptionOutputError


def normalize_caption(text: str) -> str:
    if not isinstance(text, str):
        raise InvalidCaptionOutputError("Caption must be text")
    text = unicodedata.normalize("NFKC", text).casefold()
    # Preserve sentence punctuation so rules can respect clause boundaries.
    return " ".join(text.split()).strip()


# Deliberately small vocabulary of explicit context mentions, not general NLP.
# Each pattern emits a canonical concept and records the matching phrase.
SUBJECT = r"(?:is|are|man|woman|person|people|child|children|boy|girl|dog|cat)"
RULES = {
    "scene_labels": {
        "kitchen": r"(?:in|inside) (?:a |the )?kitchen",
        "park": r"(?:in|at) (?:a |the )?park",
        "beach": r"(?:on|at) (?:a |the )?beach",
        "street": r"(?:on|in) (?:a |the )?street",
        "classroom": r"(?:in|inside) (?:a |the )?classroom",
        "restaurant": r"(?:in|inside|at) (?:a |the )?restaurant",
    },
    "actions": {
        "cooking": SUBJECT + r" cooking", "walking": SUBJECT + r" walking",
        "running": SUBJECT + r" running", "sitting": SUBJECT + r" sitting",
        "standing": SUBJECT + r" standing", "reading": SUBJECT + r" reading",
        "eating": SUBJECT + r" eating", "riding": SUBJECT + r" riding",
        "playing": SUBJECT + r" playing",
    },
    "roles": {},  # Caption mentions cannot reliably establish social roles yet.
    "attributes": {
        "red": r"red", "blue": r"blue", "green": r"green",
        "yellow": r"yellow", "black": r"black", "white": r"white",
    },
}
UNCERTAIN = re.compile(r"\b(?:no|not|never|without|maybe|perhaps|might|could|possibly|appears|seems|may|would|will|should|if)\b|n't\b")


class RuleBasedContextExtractor:
    """Extract supported phrases; unknown categories remain empty.

    Rules do not attach an action/attribute to a specific object. Negated or
    uncertain clauses are skipped rather than converted to positive assertions.
    """

    def extract(self, caption: CaptionResult, objects: Sequence[DetectedObject]) -> SceneContext:
        normalized = normalize_caption(caption.text)
        categories: dict[str, list[str]] = {name: [] for name in RULES}
        evidence = []
        if normalized:
            evidence.append(ContextEvidence(
                "caption", normalized, "caption",
                detail=f"model={caption.model}; revision={caption.revision}; raw={caption.text}",
                confidence=caption.confidence,
            ))
        clauses = re.split(r"[.!?;,]|\bbut\b", normalized)
        for category, rules in RULES.items():
            for value, pattern in rules.items():
                for clause in clauses:
                    if UNCERTAIN.search(clause):
                        continue
                    match = re.search(r"\b(?:" + pattern + r")\b", clause)
                    if match:
                        categories[category].append(value)
                        evidence.append(ContextEvidence(category, value, "derived_context",
                            detail=f"caption_rules_v1; phrase={match.group(0)}; clause={clause.strip()}"))
                        break
        related = []
        for index, obj in enumerate(objects):
            label = normalize_caption(obj.label)
            if label not in related:
                related.append(label)
            evidence.append(ContextEvidence("related_concepts", label, "detector",
                detail=f"instance={index}; bbox={obj.bbox}", confidence=obj.confidence))
        # Reuse only explicit extracted concepts, without external associations.
        for category, values in categories.items():
            for value in values:
                if value not in related:
                    related.append(value)
                    evidence.append(ContextEvidence("related_concepts", value, "derived_context",
                                                     detail=f"caption_rules_v1; category={category}"))
        return SceneContext(
            **{name: tuple(values) for name, values in categories.items()},
            related_concepts=tuple(related), caption=normalized or None,
            provenance=tuple(evidence),
        )
