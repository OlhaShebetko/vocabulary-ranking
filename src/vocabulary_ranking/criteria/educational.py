"""Frequency-based educational value; other pedagogical features stay unknown."""
from dataclasses import dataclass
from math import isfinite, log1p
from typing import Mapping, Sequence

from ..config import EducationalValueConfig
from ..lexical.statistics import LexicalStatisticsProvider, InvalidLexicalStatisticsError
from ..models import CEFRLevel, DetectedObject, SceneContext, VocabularyCandidate


class UnknownLexicalFrequencyError(ValueError):
    """No frequency under the strict unknown policy."""


@dataclass(frozen=True)
class EducationalValueResult:
    word: str
    final_score: float
    available_subfeatures: Mapping[str, float]
    missing_data: Mapping[str, bool]
    additional_fields: Mapping[str, str]
    policy: str


class EducationalValueScorer:
    r"""Baseline C_edu(w) = log(1+f(w)) / log(1+F), where F=max_dataset f.

    For 0 <= f <= F and F>0, the score lies in [0,1], is monotonically
    increasing, maps zero to 0 and the dataset maximum to 1. log1p compresses
    a skewed distribution and handles zero without pseudocount ambiguity.
    F is fixed by the provider, not by the current candidate batch. If F=0,
    all observed frequencies are zero and their scores are defined as 0.

    Missing frequencies are not zero observations. Configured policy emits a
    default score, zero, or an error, while evaluate() preserves missing flags.
    This proxy prioritizes frequent words; it does not claim pedagogical value
    independent of corpus choice. Extra fields remain raw; prevalence,
    communicative usefulness, POS and complexity are not inferred or scored.
    """

    def __init__(self, provider: LexicalStatisticsProvider,
                 config: EducationalValueConfig | None = None) -> None:
        self.provider = provider
        self.config = config if config is not None else EducationalValueConfig()

    def evaluate(self, candidate: VocabularyCandidate) -> EducationalValueResult:
        record = self.provider.get_statistics(candidate.word)
        frequency = record.frequency if record is not None else None
        reference = self.provider.max_frequency
        if isinstance(reference, bool) or not isfinite(reference) or reference < 0:
            raise InvalidLexicalStatisticsError("Dataset maximum must be finite and nonnegative")
        features = {"reference_max_frequency": reference}
        if frequency is None:
            if self.config.unknown_frequency == "error":
                raise UnknownLexicalFrequencyError(f"No frequency for {candidate.word}")
            score = self.config.unknown_score if self.config.unknown_frequency == "default" else 0.0
        else:
            if isinstance(frequency, bool) or not isfinite(frequency) or not 0 <= frequency <= reference:
                raise InvalidLexicalStatisticsError("Frequency must lie between zero and dataset maximum")
            logged = log1p(frequency)
            score = logged / log1p(reference) if reference > 0 else 0.0
            features.update(frequency=frequency, log_frequency=logged, normalized_frequency=score)
        return EducationalValueResult(
            candidate.word, min(1.0, max(0.0, score)), features,
            {"word": record is None, "frequency": frequency is None},
            record.additional_fields if record is not None else {}, self.config.unknown_frequency,
        )

    def score(self, candidate: VocabularyCandidate, image: object,
              objects: Sequence[DetectedObject], context: SceneContext,
              target_level: CEFRLevel) -> float:
        """Criterion scalar adapter; use evaluate() to retain features and flags."""
        return self.evaluate(candidate).final_score
