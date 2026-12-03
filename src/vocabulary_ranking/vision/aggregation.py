"""Summarize visual instances by label without ranking vocabulary."""
from collections.abc import Sequence
from dataclasses import dataclass

from ..models import DetectedObject


@dataclass(frozen=True)
class ObjectLabelSummary:
    label: str
    max_confidence: float
    instance_count: int
    total_area_ratio: float
    max_area_ratio: float
    bboxes: tuple[tuple[float, float, float, float], ...]
    centers: tuple[tuple[float, float], ...]


def aggregate_by_label(objects: Sequence[DetectedObject]) -> dict[str, ObjectLabelSummary]:
    """Keep every instance; total area is a sum, not an overlap-aware union.

    Consequently total_area_ratio can exceed 1 when boxes overlap.
    Bounding boxes and centers use normalized image coordinates.
    """
    groups: dict[str, list[DetectedObject]] = {}
    for obj in objects:
        groups.setdefault(obj.label, []).append(obj)
    return {
        label: ObjectLabelSummary(
            label=label,
            max_confidence=max(obj.confidence for obj in instances),
            instance_count=len(instances),
            total_area_ratio=sum(obj.area_ratio for obj in instances),
            max_area_ratio=max(obj.area_ratio for obj in instances),
            bboxes=tuple(obj.bbox for obj in instances),
            centers=tuple(obj.center for obj in instances),
        )
        for label, instances in groups.items()
    }
