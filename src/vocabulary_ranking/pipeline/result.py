"""Traceable end-to-end ranking output without live model objects."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..config import RankingConfig, RankingWeights
from ..criteria.evaluator import CriterionMatrix
from ..models import DetectedObject, RankedWord, SceneContext, VocabularyCandidate
from .explanation import RankedCandidateExplanation


@dataclass(frozen=True)
class RankingInputMetadata:
    image_path: Path
    width: int
    height: int
    image_format: str


@dataclass(frozen=True)
class RankingResult:
    input_metadata: RankingInputMetadata
    detected_objects: tuple[DetectedObject, ...]
    scene_context: SceneContext
    candidates: tuple[VocabularyCandidate, ...]
    ranked_words: tuple[RankedWord, ...]
    criterion_matrix: CriterionMatrix
    ranking_config: RankingConfig
    component_configuration: Mapping[str, object]
    model_identifiers: Mapping[str, str]
    stage_seconds: Mapping[str, float]
    ranking_method: str = "proposed"
    effective_weights: RankingWeights | None = None

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


    def explain(self) -> tuple["RankedCandidateExplanation", ...]:
        """Build explanations from stored evidence; never perform model inference."""
        from .explanation import explain_ranking
        return explain_ranking(self)
