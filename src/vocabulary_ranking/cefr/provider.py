"""Strict local CSV/JSON lexicon loader; no downloads or guessed annotations."""
import csv
import json
from pathlib import Path
from typing import Protocol
import unicodedata

from ..models import CEFRLevel


class CEFRProvider(Protocol):
    def get_level(self, word: str) -> CEFRLevel | None: ...


class InvalidCEFRLexiconError(ValueError):
    """Invalid schema, level annotation, or conflicting duplicate entries."""


def normalize_word(word: str) -> str:
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a nonempty string")
    return " ".join(unicodedata.normalize("NFKC", word).casefold().split())


class LocalCEFRProvider:
    """Load CSV word,cefr or JSON [{\"word\": ..., \"cefr\": ...}].

    Lookup normalizes case/whitespace only; no stemming, synonym transfer, or
    invented levels. Candidates should already be lemmatized by the generator.
    Same-level duplicates are harmless; conflicting annotations fail explicitly.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._levels: dict[str, CEFRLevel] = {}
        try:
            with self.path.open(encoding="utf-8-sig", newline="") as stream:
                if self.path.suffix.lower() == ".csv":
                    reader = csv.DictReader(stream)
                    if reader.fieldnames is None or set(reader.fieldnames) != {"word", "cefr"} or len(reader.fieldnames) != 2:
                        raise InvalidCEFRLexiconError("CSV must have exactly word,cefr columns")
                    rows = list(reader)
                elif self.path.suffix.lower() == ".json":
                    rows = json.load(stream)
                    if not isinstance(rows, list):
                        raise InvalidCEFRLexiconError("JSON lexicon must be an array of records")
                else:
                    raise InvalidCEFRLexiconError("Lexicon must be CSV or JSON")
            for index, row in enumerate(rows, start=1):
                if not isinstance(row, dict) or set(row) != {"word", "cefr"}:
                    raise InvalidCEFRLexiconError(f"Record {index} must contain word and cefr")
                try:
                    word = normalize_word(row["word"])
                    raw_level = row["cefr"]
                    if not isinstance(raw_level, str):
                        raise ValueError("CEFR annotation must be a string")
                    level = CEFRLevel(raw_level.strip())
                except (TypeError, ValueError) as exc:
                    raise InvalidCEFRLexiconError(f"Invalid CEFR record {index}: {row}") from exc
                if word in self._levels and self._levels[word] != level:
                    raise InvalidCEFRLexiconError(f"Conflicting levels for {word}")
                self._levels[word] = level
        except (json.JSONDecodeError, csv.Error, UnicodeError) as exc:
            raise InvalidCEFRLexiconError(f"Cannot parse lexicon: {self.path}") from exc

    def get_level(self, word: str) -> CEFRLevel | None:
        return self._levels.get(normalize_word(word))
