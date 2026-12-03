"""Local dictionary lemmatization and conservative English token filtering."""
from functools import lru_cache
import re
from typing import Protocol
import unicodedata

import simplemma

# Deliberately explicit, versioned prototype stopword set. Content words such
# as colors, spatial nouns, and actions are retained.
STOPWORDS = frozenset("""
a an the and or but if as while of at by for from in into on onto out over
through to under up upon with without about above below between during
is am are was were be been being have has had having do does did doing
can could may might must shall should will would not no nor yes
this that these those there here it its itself i me my mine myself
we us our ours ourselves you your yours yourself yourselves he him his
himself she her hers herself they them their theirs themselves
who whom whose which what when where why how all any both each either
few many more most much neither other some such only own same so than
too very just also again once then now s t d ll re ve m
""".split())
SPECIAL_TOKENS = re.compile(r"<[^>]*>|\[(?:cls|sep|pad|unk|mask|bos|eos)\]", re.IGNORECASE)
TOKEN = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
ENGLISH_WORD = re.compile(r"[a-z]{2,}")


class LexicalNormalizer(Protocol):
    def normalize(self, text: str) -> tuple[str, ...]: ...


class EnglishLexicalNormalizer:
    """Only single words recognized by simplemma's bundled English dictionary.

    This is a lexical filter, not sentence-level language identification or
    POS disambiguation. Unknown names/neologisms are deliberately excluded.
    """

    @staticmethod
    @lru_cache(maxsize=8192)
    def _lemma(token: str) -> str | None:
        if token in STOPWORDS:
            return None
        lemma = simplemma.lemmatize(token, lang="en").lower()
        if lemma in STOPWORDS or not ENGLISH_WORD.fullmatch(lemma):
            return None
        if not simplemma.is_known(token, lang="en") and not simplemma.is_known(lemma, lang="en"):
            return None
        return lemma

    def normalize(self, text: str) -> tuple[str, ...]:
        if not isinstance(text, str):
            raise ValueError("Lexical input must be a string")
        text = unicodedata.normalize("NFKC", text).lower().strip()
        text = SPECIAL_TOKENS.sub(" ", text)
        text = re.sub(r"https?://\S+|\b\S+@\S+", " ", text)
        words = []
        for match in TOKEN.finditer(text):
            token = match.group().replace("’", "'")
            if token.endswith("'s"):
                token = token[:-2]
            # Reject whole Unicode/alphanumeric tokens, not fragments of them.
            if not ENGLISH_WORD.fullmatch(token):
                continue
            lemma = self._lemma(token)
            if lemma is not None and lemma not in words:
                words.append(lemma)
        return tuple(words)
