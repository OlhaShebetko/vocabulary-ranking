"""Validated CSV lexical statistics with extensible, uninterpreted extra fields."""
import csv
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol
import unicodedata


class InvalidLexicalStatisticsError(ValueError):
    """Invalid schema, frequency, or conflicting duplicate lexical records."""


@dataclass(frozen=True)
class LexicalStatistics:
    word: str
    frequency: float | None
    additional_fields: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.frequency is not None:
            if isinstance(self.frequency, bool) or not isfinite(self.frequency) or self.frequency < 0:
                raise InvalidLexicalStatisticsError("Frequency must be finite and nonnegative")
        object.__setattr__(self, "additional_fields", MappingProxyType(dict(self.additional_fields)))


class LexicalStatisticsProvider(Protocol):
    @property
    def max_frequency(self) -> float: ...

    def get_statistics(self, word: str) -> LexicalStatistics | None: ...


def _key(word: str) -> str:
    if not isinstance(word, str) or not word.strip():
        raise InvalidLexicalStatisticsError("word must be a nonempty string")
    return " ".join(unicodedata.normalize("NFKC", word).casefold().split())


class LocalLexicalStatisticsProvider:
    """Read word,frequency CSV, accepting additional named columns.

    Frequencies must be raw nonnegative counts/rates in consistent corpus units,
    not logged scores or frequency ranks. A blank cell means missing, not zero.
    Lookup is case/whitespace normalized; it does not invent lemmas or synonyms.
    Dataset-wide maximum is independent of the current candidate list.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: dict[str, LexicalStatistics] = {}
        try:
            with self.path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                headers = reader.fieldnames
                if not headers or not {"word", "frequency"}.issubset(headers) or len(set(headers)) != len(headers) or any(not h.strip() for h in headers):
                    raise InvalidLexicalStatisticsError("CSV needs unique word,frequency columns")
                for line, row in enumerate(reader, start=2):
                    if None in row or any(value is None for value in row.values()):
                        raise InvalidLexicalStatisticsError(f"Malformed CSV row {line}")
                    try:
                        word = _key(row["word"])
                        raw = row["frequency"].strip()
                        frequency = float(raw) if raw else None
                        record = LexicalStatistics(word, frequency,
                            {name: value for name, value in row.items() if name not in {"word", "frequency"}})
                    except ValueError as exc:
                        raise InvalidLexicalStatisticsError(f"Invalid lexical record on line {line}") from exc
                    if word in self._records and self._records[word] != record:
                        raise InvalidLexicalStatisticsError(f"Conflicting records for {word}")
                    self._records[word] = record
        except (csv.Error, UnicodeError) as exc:
            raise InvalidLexicalStatisticsError(f"Cannot parse statistics: {self.path}") from exc
        self._max_frequency = max((r.frequency for r in self._records.values() if r.frequency is not None), default=0.0)

    @property
    def max_frequency(self) -> float:
        return self._max_frequency

    def get_statistics(self, word: str) -> LexicalStatistics | None:
        return self._records.get(_key(word))
