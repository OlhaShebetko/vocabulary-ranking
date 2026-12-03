"""Transparent ranking metrics with explicit cutoff and duplicate conventions."""
from collections.abc import Iterable, Mapping, Sequence
from math import expm1, isfinite, log, log2
from numbers import Real

Relevance = Mapping[str, float] | Iterable[str]


def _k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer")


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Ranking identifiers must be nonempty strings")


def _judgments(reference: Relevance) -> dict[str, float]:
    if isinstance(reference, str):
        raise ValueError("Reference must be identifiers or a relevance mapping")
    if isinstance(reference, Mapping):
        result = {}
        for word, grade in reference.items():
            _identifier(word)
            if isinstance(grade, bool) or not isinstance(grade, Real) or not isfinite(grade) or grade < 0:
                raise ValueError("Relevance grades must be finite and nonnegative")
            result[word] = float(grade)
        return result
    result = {}
    for word in reference:
        _identifier(word)
        result[word] = 1.0
    return result


def _prediction(predicted: Sequence[str]) -> list[str]:
    if isinstance(predicted, str):
        raise ValueError("Predictions must be a sequence of identifiers")
    result = list(predicted)
    for word in result:
        _identifier(word)
    return result


def _binary_hits(predicted: Sequence[str], relevant: set[str]) -> list[int]:
    seen = set()
    hits = []
    for word in predicted:
        hits.append(int(word not in seen and word in relevant))
        seen.add(word)
    return hits


def precision_at_k(predicted: Sequence[str], reference: Relevance, k: int) -> float:
    r"""P@K = (sum_{i=1}^K hit_i)/K.

    Grades >0 are binary relevant. Only the first occurrence can be a hit;
    duplicates consume positions. Missing positions when K>length count as
    nonrelevant, so the denominator is requested K, not retrieved length.
    """
    _k(k)
    judgments = _judgments(reference)
    hits = _binary_hits(_prediction(predicted)[:k], {w for w,g in judgments.items() if g > 0})
    return sum(hits)/k


def recall_at_k(predicted: Sequence[str], reference: Relevance, k: int) -> float:
    r"""Recall@K = sum_{i=1}^K hit_i / |Rel|; return 0 when |Rel|=0."""
    _k(k)
    relevant = {w for w,g in _judgments(reference).items() if g > 0}
    hits = _binary_hits(_prediction(predicted)[:k], relevant)
    return sum(hits)/len(relevant) if relevant else 0.0


def f1_at_k(predicted: Sequence[str], reference: Relevance, k: int) -> float:
    """F1@K = 2*P@K*Recall@K/(P@K+Recall@K), or 0 for zero denominator."""
    judgments = _judgments(reference)
    precision = precision_at_k(predicted, judgments, k)
    recall = recall_at_k(predicted, judgments, k)
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0


def average_precision(predicted: Sequence[str], reference: Relevance, k: int | None = None) -> float:
    r"""AP = (1/|Rel|) sum_{i=1}^n (P@i * hit_i).

    Unretrieved relevant identifiers remain in |Rel|. Grades >0 are binary.
    Duplicate predictions consume positions and never add a second hit.
    Optional cutoff truncates the sum, retaining the full |Rel| denominator
    (this convention can differ from libraries that use min(|Rel|,K)).
    No relevant judgments or empty predictions yield 0.
    """
    if k is not None:
        _k(k)
    relevant = {w for w,g in _judgments(reference).items() if g > 0}
    predictions = _prediction(predicted)
    hits = _binary_hits(predictions if k is None else predictions[:k], relevant)
    accumulated = 0
    total = 0.0
    for rank, hit in enumerate(hits, start=1):
        accumulated += hit
        if hit:
            total += accumulated/rank
    return total/len(relevant) if relevant else 0.0


def mean_average_precision(rankings: Sequence[Sequence[str]], references: Sequence[Relevance],
                           k: int | None = None) -> float:
    r"""MAP = (1/Q) sum_q AP_q, including no-relevant queries as AP=0.

    Require matching query/reference counts; Q=0 yields 0. Each query has equal
    weight regardless of ranking length or number of relevant identifiers.
    """
    if k is not None:
        _k(k)
    if len(rankings) != len(references):
        raise ValueError("Ranking and reference query counts must match")
    return sum(average_precision(r,j,k) for r,j in zip(rankings,references))/len(rankings) if rankings else 0.0


def _scaled_gain(grade: float, maximum: float) -> float:
    # Equivalent to (2**grade-1)/(2**maximum-1), avoiding overflow for large
    # finite grades. This common scaling cancels in DCG/IDCG.
    if grade <= 0:
        return 0.0
    return (2.0**(grade-maximum)) * (-expm1(-grade*log(2))) / (-expm1(-maximum*log(2)))


def ndcg_at_k(predicted: Sequence[str], reference: Relevance, k: int) -> float:
    r"""DCG@K=sum_{i=1}^K (2^{rel_i}-1)/log2(i+1); NDCG=DCG/IDCG.

    IDCG uses all supplied judgments sorted by grade, truncated to K, including
    relevant items absent from predictions. Binary references have rel∈{0,1}.
    Repeated identifiers gain 0 after their first position. If IDCG=0, return 0.
    Gains are rescaled by a common maximum for numerical stability, leaving the
    ratio mathematically unchanged. Unjudged identifiers have relevance 0.
    """
    _k(k)
    judgments = _judgments(reference)
    predictions = _prediction(predicted)[:k]
    maximum = max(judgments.values(), default=0.0)
    if maximum == 0:
        return 0.0
    seen = set()
    dcg = 0.0
    for rank, word in enumerate(predictions, start=1):
        if word not in seen:
            dcg += _scaled_gain(judgments.get(word,0.0),maximum)/log2(rank+1)
        seen.add(word)
    ideal = sorted(judgments.values(),reverse=True)[:k]
    idcg = sum(_scaled_gain(grade,maximum)/log2(rank+1) for rank,grade in enumerate(ideal,start=1))
    return min(1.0,max(0.0,dcg/idcg))
