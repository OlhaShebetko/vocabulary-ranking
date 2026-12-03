"""Deterministic EFLLex/SUBTLEX-US conversion; never infer missing values."""
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
from math import isfinite, fsum
from pathlib import Path
import unicodedata
import zipfile

from ..vocabulary.normalization import EnglishLexicalNormalizer, TOKEN

EFLL_SOURCE = "https://cental.uclouvain.be/cefrlex/static/resources/en/EFLLex.tsv"
SUBTLEX_SOURCE = "https://www.ugent.be/plone_portal/pp/experimentele-psychologie/en/research/documents/subtlexus/overview.htm"
LEVELS = ("A1", "A2", "B1", "B2", "C1")


class ResourceValidationError(ValueError):
    """Invalid resource schema or row; no guessed substitution is made."""


def _table(path, encoding):
    path = Path(path)
    member = None
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.startswith("__MACOSX/")
                     and name.lower().endswith((".txt", ".tsv", ".csv"))]
            if len(names) != 1:
                raise ResourceValidationError("ZIP must contain exactly one text resource")
            member = names[0]
            raw = archive.read(member)
    else:
        raw = path.read_bytes()
    try:
        text = raw.decode(encoding)
    except UnicodeError as exc:
        raise ResourceValidationError(f"Cannot decode {path}; set --encoding explicitly") from exc
    first = text.splitlines()[0] if text.splitlines() else ""
    delimiter = "\t" if "\t" in first else ","
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    headers = reader.fieldnames or []
    keys = [h.strip().casefold() for h in headers]
    if not headers or any(not k for k in keys) or len(set(keys)) != len(keys):
        raise ResourceValidationError("Resource requires nonempty unique headers")
    reader.fieldnames = keys
    return reader, {"path": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "table_sha256": hashlib.sha256(raw).hexdigest(), "archive_member": member,
                    "headers": headers, "encoding": encoding, "delimiter": delimiter}


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ResourceValidationError("Missing or nonnumeric frequency") from exc
    if not isfinite(number) or number < 0:
        raise ResourceValidationError("Frequency must be finite and nonnegative")
    return number


def _unit(raw, normalizer):
    if not isinstance(raw, str) or not raw.strip():
        raise ResourceValidationError("Missing word")
    surface = unicodedata.normalize("NFKC", raw).lower().strip()
    # Never turn a multiword expression into an unrelated single-word lemma.
    if len(list(TOKEN.finditer(surface))) != 1 or any(c.isspace() for c in surface):
        return surface, None
    words = normalizer.normalize(surface)
    return surface, words[0] if len(words) == 1 else None


def _write(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def prepare_lexical_resources(efllex, subtlex, *, output_dir="data", encoding="utf-8-sig",
                              skip_malformed=False, efllex_version=None, subtlex_version=None):
    """Map EFLLex to earliest positive level, aggregating POS/forms by max per level.

    EFLLex is a frequency profile, not an authoritative single CEFR label.
    The derived label is earliest observed exposure; no threshold is tuned.
    Zero at all levels is unannotated and omitted, not assigned a level.
    SUBTLWF is preserved in per-million units. Distinct normalized surface forms
    mapped to one lemma are summed; repeated identical surface records count once.
    Conflicting frequencies for one surface form fail (or are skipped explicitly).
    Defaults are strict: malformed rows prevent all output generation.
    """
    normalizer = EnglishLexicalNormalizer()
    ef_reader, ef_meta = _table(efllex, encoding)
    sf_reader, sf_meta = _table(subtlex, encoding)
    ef_columns = [f"level_freq@{level.lower()}" for level in LEVELS]
    if not {"word", *ef_columns} <= set(ef_reader.fieldnames):
        raise ResourceValidationError("EFLLex requires word and level_freq@a1..level_freq@c1 headers")
    candidates = [h for h in sf_reader.fieldnames if h.replace("_", "") == "subtlwf"]
    if "word" not in sf_reader.fieldnames or len(candidates) != 1:
        raise ResourceValidationError("SUBTLEX-US requires Word and SUBTLWF (or SUBTL_WF), not count/log/Zipf")
    stats = {resource: Counter() for resource in ("efllex", "subtlex_us")}
    errors = {resource: [] for resource in stats}
    profiles, surfaces = {}, {}
    for name, reader in (("efllex", ef_reader), ("subtlex_us", sf_reader)):
        for row in reader:
            stats[name]["input_rows"] += 1
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ResourceValidationError("Row width does not match header")
                surface, lemma = _unit(row["word"], normalizer)
                values = tuple(_number(row[c]) for c in ef_columns) if name == "efllex" else (_number(row[candidates[0]]),)
                if lemma is None:
                    stats[name]["filtered_rows"] += 1
                    continue
                if name == "efllex":
                    if not any(values):
                        stats[name]["unannotated_rows"] += 1
                        continue
                    if lemma in profiles:
                        stats[name]["duplicates_resolved"] += 1
                        profiles[lemma] = tuple(max(a, b) for a, b in zip(profiles[lemma], values))
                    else:
                        profiles[lemma] = values
                else:
                    if surface in surfaces:
                        if surfaces[surface] != (lemma, values[0]):
                            raise ResourceValidationError(f"Conflicting SUBTLWF for surface {surface}")
                        stats[name]["duplicates_resolved"] += 1
                        continue
                    surfaces[surface] = (lemma, values[0])
                stats[name]["accepted_rows"] += 1
            except ResourceValidationError as exc:
                stats[name]["malformed_rows"] += 1
                errors[name].append({"line": reader.line_num, "reason": str(exc)})
                if not skip_malformed:
                    raise ResourceValidationError(f"{name} line {reader.line_num}: {exc}") from exc
    levels = {word: next(level for level, value in zip(LEVELS, values) if value > 0)
              for word, values in profiles.items()}
    groups = {}
    for surface, (lemma, frequency) in sorted(surfaces.items()):
        if lemma in groups:
            stats["subtlex_us"]["duplicates_resolved"] += 1
        groups.setdefault(lemma, []).append(frequency)
    frequencies = {word: fsum(values) for word, values in groups.items()}
    if not levels or not frequencies:
        raise ResourceValidationError("Preparation produced an empty resource; check schema/normalization")
    if any(not isfinite(value) for value in frequencies.values()):
        raise ResourceValidationError("Aggregated frequency overflow")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "cefr.csv", ("word", "cefr"), sorted(levels.items()))
    _write(output / "lexical_statistics.csv", ("word", "frequency"), sorted(frequencies.items()))
    _write(output / "efllex_profiles.csv", ("word", *LEVELS), ((word, *values) for word, values in sorted(profiles.items())))
    shared = set(levels) & set(frequencies)
    summary = {"cefr_entries": len(levels), "frequency_entries": len(frequencies),
               "cefr_distribution": {level: sum(v == level for v in levels.values()) for level in LEVELS},
               "coverage": {"shared_lemmas": len(shared), "cefr_with_frequency_ratio": len(shared)/len(levels),
                            "frequency_with_cefr_ratio": len(shared)/len(frequencies),
                            "cefr_without_frequency": len(set(levels)-shared),
                            "frequency_without_cefr": len(set(frequencies)-shared)},
               "rows": {name: {key: counter[key] for key in ("input_rows", "accepted_rows", "filtered_rows",
                          "unannotated_rows", "duplicates_resolved", "malformed_rows")} for name, counter in stats.items()}}
    metadata = {"preprocessing_version": "1", "preprocessed_at": datetime.now(timezone.utc).isoformat(),
                "sources": {"efllex": {**ef_meta, "url": EFLL_SOURCE, "declared_version": efllex_version},
                            "subtlex_us": {**sf_meta, "url": SUBTLEX_SOURCE, "declared_version": subtlex_version}},
                "rules": {"normalizer": "EnglishLexicalNormalizer: NFKC/lowercase/simplemma English lemmas; existing stopwords/known-word filter",
                          "unit_policy": "single lexical units only; multiwords filtered, never split",
                          "cefr_mapping": "earliest A1..C1 with positive level_freq; max per level across POS/normalized lemma duplicates",
                          "frequency": "SUBTLWF per million; dedupe identical surface records; sum distinct surface forms per lemma",
                          "malformed_policy": "skip and report" if skip_malformed else "error",
                          "c2": "not annotated by EFLLex; never inferred"},
                "normalizer_versions": {"simplemma": version("simplemma"), "python": __import__('platform').python_version()},
                "normalizer_sha256": hashlib.sha256(Path(__file__).parents[1].joinpath("vocabulary/normalization.py").read_bytes()).hexdigest(),
                "experiment_target_levels": ["A2", "B1", "B2"], "statistics": summary, "malformed_rows": errors,
                "outputs": {name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                            for name in ("cefr.csv", "lexical_statistics.csv", "efllex_profiles.csv")}}
    (output / "lexical_resources.metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
