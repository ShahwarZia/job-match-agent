"""Matching whole phrases in plain text: the profile check against the CV,
and the pre-score and the rating checks against job ads.

A phrase occurs when its normalized form occurs in the normalized text with
no word character right before or after it. Unlike ``\\b``, this also works
for "C++", "C#" or ".NET". Each pattern is an escaped literal between two
lookarounds, so it cannot backtrack on long ad text.
"""

import re
import unicodedata
from collections.abc import Sequence

_DASHES = (
    "\N{HYPHEN}\N{NON-BREAKING HYPHEN}\N{FIGURE DASH}"
    "\N{EN DASH}\N{EM DASH}\N{MINUS SIGN}"
)
_SINGLE_QUOTES = (
    "\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}"
    "\N{SINGLE LOW-9 QUOTATION MARK}\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}"
    "\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}"
    "\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}"
)
_DOUBLE_QUOTES = (
    "\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"
    "\N{DOUBLE LOW-9 QUOTATION MARK}\N{DOUBLE HIGH-REVERSED-9 QUOTATION MARK}"
    "\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}"
    "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}"
)
_TYPOGRAPHY = str.maketrans(
    dict.fromkeys(_DASHES, "-")
    | dict.fromkeys(_SINGLE_QUOTES, "'")
    | dict.fromkeys(_DOUBLE_QUOTES, '"')
)


def normalize(text: str) -> str:
    """NFKC, dashes and quotes made plain, casefolded, all whitespace (line
    breaks included) collapsed to single spaces."""
    plain = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY)
    return " ".join(plain.casefold().split())


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """The pattern of ``phrase`` as a whole phrase, for normalized text."""
    return re.compile(rf"(?<!\w){re.escape(normalize(phrase))}(?!\w)")


class PhraseMatcher:
    """Fixed phrases, compiled once, to look for in many texts."""

    def __init__(self, phrases: Sequence[str]) -> None:
        # An empty phrase would occur everywhere.
        self._patterns = [
            (phrase, phrase_pattern(phrase)) for phrase in phrases if normalize(phrase)
        ]

    def found_in(self, text: str) -> tuple[str, ...]:
        """The phrases that occur in ``text``, each once, in phrase order."""
        plain = normalize(text)
        return tuple(
            phrase for phrase, pattern in self._patterns if pattern.search(plain)
        )
