"""Post-hoc evidence explanations: preserve all ranking arithmetic."""
from dataclasses import asdict, dataclass
from typing import Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from .result import RankingResult


@dataclass(frozen=True)
class RankedCandidateExplanation:
    word: str
    sources: tuple[str, ...]
    provenance: Mapping[str, object]
    criteria: Mapping[str, object]
    final: Mapping[str, object]


def explain_ranking(result: "RankingResult") -> tuple[RankedCandidateExplanation, ...]:
    """Explain TOP-K from raw breakdown and actual normalized aggregation scores.

    Missing diagnostic values remain None; no confidence/frequency is invented.
    Contributions equal weight*normalized criterion. Tiny final clamping from
    accepted weight tolerance is exposed as clipping_adjustment rather than
    silently modifying any contribution or ranking score.
    """
    by_word = {row.candidate.word: row for row in result.criterion_matrix.rows}
    weights = (result.effective_weights or result.ranking_config.weights).as_dict()
    scorer_settings = result.criterion_matrix.scorer_provenance
    explanations = []
    for ranked in result.ranked_words:
        row = by_word[ranked.word]
        breakdown = row.breakdown or {}
        visual = breakdown.get("visual")
        semantic = breakdown.get("semantic")
        cefr = breakdown.get("cefr")
        educational = breakdown.get("educational")
        contextual = breakdown.get("context")
        cefr_level = cefr.word_level if cefr is not None else row.provenance.get("word_cefr")
        cefr_config = scorer_settings.get("cefr", {}).get("config", {})
        features = educational.available_subfeatures if educational is not None else {}
        contextual_scores = asdict(contextual.sub_scores) if contextual is not None else {}
        criteria = {
            "C_vis": {**(asdict(visual.sub_scores) if visual is not None else {
                "confidence": None, "area": None, "count": None, "position": None}),
                "score": row.raw_scores.visual},
            "C_sem": {"clip_similarity": semantic.clip_similarity if semantic is not None else None,
                      "prompt": semantic.prompt if semantic is not None else None,
                      "transformed_score": row.raw_scores.semantic},
            "C_level": {"detected_cefr": cefr_level, "target_cefr": result.ranking_config.target_level,
                        "distance": abs(cefr_level.ordinal-result.ranking_config.target_level.ordinal) if cefr_level is not None else None,
                        "lambda": cefr_config.get("decay_lambda"), "unknown": row.missing_data.get("cefr"),
                        "score": row.raw_scores.cefr},
            "C_edu": {"frequency": features.get("frequency"),
                      "transformed_frequency": features.get("log_frequency"),
                      "normalized_frequency": features.get("normalized_frequency"),
                      "reference_max_frequency": features.get("reference_max_frequency"),
                      "score": row.raw_scores.educational},
            "C_ctx": {"object_evidence": contextual_scores.get("direct_object"),
                      "caption_evidence": contextual_scores.get("caption"),
                      "scene_evidence": contextual_scores.get("scene"),
                      "action_evidence": contextual_scores.get("action"),
                      "role_evidence": contextual_scores.get("role"),
                      "attribute_evidence": contextual_scores.get("attribute"),
                      "grounding": contextual_scores.get("grounding"),
                      "source_diversity": contextual_scores.get("independent_sources"),
                      "description_support": contextual_scores.get("description"),
                      "final_contextual_score": row.raw_scores.context},
        }
        normalized = ranked.scores.as_dict()
        contributions = {name: normalized[name]*weights[name] for name in weights}
        total = sum(contributions.values())
        explanations.append(RankedCandidateExplanation(
            ranked.word, row.candidate.sources,
            {**row.provenance, "missing_data": dict(row.missing_data),
             "scene_evidence": result.criterion_matrix.context_provenance,
             "scorers": scorer_settings}, criteria,
            {"raw_criterion_scores": row.raw_scores.as_dict(), "criterion_scores": normalized,
             "criterion_weights": weights, "weighted_contributions": contributions,
             "weighted_sum": total, "clipping_adjustment": ranked.final_score-total,
             "R": ranked.final_score, "rank": ranked.rank, "ranking_method": result.ranking_method,
             "normalization": result.criterion_matrix.normalization_parameters},
        ))
    return tuple(explanations)
