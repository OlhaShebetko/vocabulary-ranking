"""Local JSON/JSONL ingestion; explicit metadata and no remote datasets."""
import json
from pathlib import Path

from .schema import DatasetMetadata, DatasetValidationError, ExperimentDataset, ExperimentSample


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DatasetValidationError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise DatasetValidationError(f"Invalid JSON: {path}") from exc


def load_dataset(path: str | Path, *, metadata_path: str | Path | None = None) -> ExperimentDataset:
    """JSON envelope {metadata,samples}; JSONL rows plus metadata sidecar.

    JSONL defaults to <stem>.metadata.json next to the file. Images are resolved
    relative to the sample file, not cwd. Duplicate keys are rejected before
    normalization so annotations cannot silently overwrite each other.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = read_json(path)
        if not isinstance(payload, dict) or set(payload) != {"metadata", "samples"}:
            raise DatasetValidationError("JSON dataset needs metadata and samples")
        metadata, rows = payload["metadata"], payload["samples"]
    elif path.suffix.lower() == ".jsonl":
        metadata = read_json(Path(metadata_path) if metadata_path is not None else path.with_suffix(".metadata.json"))
        rows = []
        for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line, object_pairs_hook=_unique_pairs))
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(f"Invalid JSONL line {index}") from exc
    else:
        raise DatasetValidationError("Dataset file must be JSON or JSONL")
    if not isinstance(metadata, dict) or not isinstance(rows, list):
        raise DatasetValidationError("Invalid dataset envelope")
    try:
        meta = DatasetMetadata(**metadata)
        if meta.dataset_role.value == "final_blind_holdout" or path.name == "final_holdout.json":
            from .holdout import verify_holdout
            if path.name != "final_holdout.json":
                from .schema import DataLeakageError
                raise DataLeakageError("Final blind holdout must be loaded from its sealed directory")
            verify_holdout(path.parent, verify_images=False)
        samples = []
        for row in rows:
            if not isinstance(row, dict):
                raise DatasetValidationError("Sample must be a JSON object")
            values = dict(row)
            for old, new in (("expert_ranking", "reference_vocabulary"), ("relevance", "reference_relevance")):
                if old in values:
                    if new in values:
                        raise DatasetValidationError(f"Ambiguous legacy/canonical fields: {old}/{new}")
                    values[new] = values.pop(old)
            if (not isinstance(values.get("reference_vocabulary"), (list, tuple)) or
                    not isinstance(values.get("reference_relevance"), dict)):
                raise DatasetValidationError("Samples require explicit reference_vocabulary and reference_relevance")
            values["image"] = path.parent / values["image"]
            samples.append(ExperimentSample(**values))
        return ExperimentDataset(meta, tuple(samples))
    except (TypeError, KeyError) as exc:
        raise DatasetValidationError(f"Invalid dataset schema: {exc}") from exc
