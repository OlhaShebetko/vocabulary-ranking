"""Generate lexical candidates and provenance without scoring or ranking."""
from collections.abc import Sequence

from ..models import DetectedObject, SceneContext, VocabularyCandidate
from .normalization import EnglishLexicalNormalizer, LexicalNormalizer

CONTEXT_SOURCES = (
    ("scene_labels", "scene"), ("actions", "action"), ("roles", "role"),
    ("attributes", "attribute"), ("related_concepts", "related_concept"),
)


class VocabularyCandidateGenerator:
    """Implement VocabularyGenerator with stable first-seen output order.

    Multiword structured inputs are split for the current prototype, but their
    original forms are retained in metadata for future expression support.
    Caption sentences are preserved as original_units rather than asserted to
    be multiword lexical expressions. A custom normalizer can be injected.
    """

    def __init__(self, normalizer: LexicalNormalizer | None = None) -> None:
        self.normalizer = normalizer if normalizer is not None else EnglishLexicalNormalizer()

    def generate(self, objects: Sequence[DetectedObject], context: SceneContext) -> list[VocabularyCandidate]:
        if not isinstance(context, SceneContext):
            raise ValueError("context must be SceneContext")
        if any(not isinstance(obj, DetectedObject) for obj in objects):
            raise ValueError("objects must contain DetectedObject instances")
        units = [(obj.label, "object") for obj in objects]
        for field, source in CONTEXT_SOURCES:
            units.extend((text, source) for text in getattr(context, field))
        if context.caption:
            units.append((context.caption, "caption"))
        entries: dict[str, dict[str, list]] = {}
        for text, source in units:
            words = self.normalizer.normalize(text)
            for word in words:
                entry = entries.setdefault(word, dict(sources=[], original_units=[], multiword_expressions=[]))
                if source not in entry["sources"]:
                    entry["sources"].append(source)
                original = (source, text)
                if original not in entry["original_units"]:
                    entry["original_units"].append(original)
                if source != "caption" and len(words) > 1 and text not in entry["multiword_expressions"]:
                    entry["multiword_expressions"].append(text)
        return [VocabularyCandidate(
            word=word, sources=tuple(entry["sources"]),
            metadata={"original_units": tuple(entry["original_units"]),
                      "multiword_expressions": tuple(entry["multiword_expressions"])},
        ) for word, entry in entries.items()]
