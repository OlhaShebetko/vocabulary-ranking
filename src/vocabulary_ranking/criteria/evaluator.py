"""Build a candidate-by-criterion matrix without aggregation or ranking."""
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from math import isfinite
from numbers import Real
from pathlib import Path

from ..models import CEFRLevel, ContextEvidence, CriterionScores, DetectedObject, SceneContext, VocabularyCandidate
from ..vision.image import ImageData
from .cefr import CEFRSuitabilityScorer
from .contextual import ContextualSuitabilityScorer
from .educational import EducationalValueScorer
from .semantic import SemanticRelevanceScorer
from .visual import VisualRelevanceScorer

CRITERIA = ("visual", "semantic", "cefr", "educational", "context")


class InvalidCriterionScoreError(ValueError):
    """A scorer returned an invalid scalar or misaligned semantic batch."""


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: VocabularyCandidate
    raw_scores: CriterionScores
    missing_data: Mapping[str, bool]
    breakdown: Mapping[str, object] | None
    provenance: Mapping[str, object]
    normalized_scores: CriterionScores | None = None


@dataclass(frozen=True)
class CriterionMatrix:
    """Rows retain input order and duplicates; shared provenance is stored once."""
    rows: tuple[CandidateEvaluation, ...]
    target_level: CEFRLevel
    image_source: Path
    context_provenance: tuple[ContextEvidence, ...]
    scorer_provenance: Mapping[str, Mapping[str, object]]
    columns: tuple[str, ...] = CRITERIA
    normalization_parameters: Mapping[str, object] | None = None

    def as_values(self, *, normalized: bool = False) -> tuple[tuple[float, ...], ...]:
        if normalized and any(row.normalized_scores is None for row in self.rows):
            raise ValueError("Matrix has not been normalized")
        return tuple(tuple(getattr(row.normalized_scores if normalized else row.raw_scores, name)
                           for name in self.columns) for row in self.rows)


def _score(value: object, criterion: str, word: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise InvalidCriterionScoreError(f"Invalid {criterion} score for {word}: {value!r}")
    return float(value)


def _provenance(scorer: object) -> dict[str, object]:
    result: dict[str, object] = {"implementation": f"{type(scorer).__module__}.{type(scorer).__qualname__}"}
    config = getattr(scorer, "config", None)
    if config is not None and is_dataclass(config) and not isinstance(config, type):
        result["config"] = asdict(config)
    provider = getattr(scorer, "provider", None)
    path = getattr(provider, "path", None)
    if isinstance(path, (str, Path)):
        result["dataset_path"] = str(path)
    return result


@dataclass
class MultiCriteriaEvaluator:
    """Compose five reusable scorers into validated evidence-bearing rows.

    All scorers are supplied once and reused; no models are constructed here.
    Semantic score_batch is called exactly once for a nonempty candidate list,
    enabling one CLIP image encoding plus batched text encoding (and its caches).
    Other scorers' evaluate methods retain missing-data and explanations.
    Main scores are already calibrated [0,1] scalars, called 'raw' because they
    precede any downstream normalization/aggregation. Errors propagate; missing
    annotations follow the provider scorer policies rather than guessed values.
    """
    visual: VisualRelevanceScorer
    semantic: SemanticRelevanceScorer
    cefr: CEFRSuitabilityScorer
    educational: EducationalValueScorer
    contextual: ContextualSuitabilityScorer

    def evaluate(self, image: ImageData, objects: Sequence[DetectedObject],
                 context: SceneContext, candidates: Sequence[VocabularyCandidate],
                 target_level: CEFRLevel, *, include_breakdown: bool = True) -> CriterionMatrix:
        if not isinstance(image, ImageData) or not isinstance(context, SceneContext):
            raise ValueError("Expected ImageData and SceneContext")
        if any(not isinstance(obj, DetectedObject) for obj in objects):
            raise ValueError("objects must contain DetectedObject instances")
        if any(not isinstance(candidate, VocabularyCandidate) for candidate in candidates):
            raise ValueError("candidates must contain VocabularyCandidate instances")
        target = CEFRLevel(target_level)
        provenance = {name: _provenance(scorer) for name, scorer in (
            ("visual", self.visual), ("semantic", self.semantic), ("cefr", self.cefr),
            ("educational", self.educational), ("context", self.contextual))}
        rows = []
        if candidates:
            semantic_details = None
            if isinstance(self.semantic, SemanticRelevanceScorer):
                semantic_details = self.semantic.evaluate_batch(candidates, image)
                semantic_scores = [result.final_score for result in semantic_details]
            else:
                semantic_scores = self.semantic.score_batch(candidates, image)
            if not isinstance(semantic_scores, Sequence) or len(semantic_scores) != len(candidates):
                raise InvalidCriterionScoreError("Semantic batch must preserve candidate count and order")
            semantic_scores = [_score(score, "semantic", candidate.word)
                               for candidate, score in zip(candidates, semantic_scores)]
            for index, (candidate, semantic) in enumerate(zip(candidates, semantic_scores)):
                visual = self.visual.evaluate(candidate, objects)
                cefr = self.cefr.evaluate(candidate, target)
                educational = self.educational.evaluate(candidate)
                contextual = self.contextual.evaluate(candidate, objects, context)
                scores = CriterionScores(
                    _score(visual.final_score, "visual", candidate.word), semantic,
                    _score(cefr.final_score, "cefr", candidate.word),
                    _score(educational.final_score, "educational", candidate.word),
                    _score(contextual.final_score, "context", candidate.word),
                )
                rows.append(CandidateEvaluation(
                    candidate, scores,
                    {"cefr": cefr.unknown_cefr, "lexical_word": educational.missing_data["word"],
                     "frequency": educational.missing_data["frequency"], "caption": not bool(context.caption)},
                    {"visual": visual, "semantic": semantic_details[index] if semantic_details is not None else None,
                     "cefr": cefr, "educational": educational,
                     "context": contextual} if include_breakdown else None,
                    {"candidate_sources": tuple(candidate.sources), "candidate_metadata": dict(candidate.metadata),
                     "matched_object_labels": visual.matched_labels,
                     "context_origins": contextual.independent_origins,
                     "matched_context_categories": contextual.matched_categories,
                     "caption_clauses": contextual.supporting_caption_clauses,
                     "word_cefr": cefr.word_level, "unknown_cefr_policy": cefr.policy,
                     "unknown_frequency_policy": educational.policy,
                     "lexical_additional_fields": dict(educational.additional_fields)},
                ))
        return CriterionMatrix(tuple(rows), target, image.source_path, tuple(context.provenance), provenance)
