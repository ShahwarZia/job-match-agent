"""CEFR levels, the wording table, and reading a level from a text.

The wording table is an assumption: there is no official mapping from words
such as "fließend" to CEFR levels. An explicit code ("C1", "Niveau B2")
always beats the wording, and of several codes or wordings the lowest
counts ("B2/C1" and "gute bis sehr gute" are both B2). A text with neither
has no level: it is unclear, never guessed.
"""

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

# A plain alias, not a ``type`` statement, like the report's Fit.
Level = Literal["A1", "A2", "B1", "B2", "C1", "C2"]
LEVELS: tuple[Level, ...] = ("A1", "A2", "B1", "B2", "C1", "C2")

# Adjective endings: "gut", "gute", "guten", "guter", "gutes", "gutem".
_ENDINGS = "(?:en|er|es|em|e)?"

# The wording table as regex fragments, matched as whole words, ignoring
# case. Each entry is one wording with its inflected and derived forms.
WORDINGS: tuple[tuple[Level, tuple[str, ...]], ...] = (
    (
        "C2",
        (
            f"verhandlungssicher{_ENDINGS}",
            "muttersprache",
            f"muttersprachlich{_ENDINGS}",
            "muttersprachler(?:in)?",
            "muttersprachniveau",
            "muttersprachenniveau",
            r"business\s+fluent",
            "native",  # also "native speaker"
            r"mother\s+tongue",
        ),
    ),
    (
        "C1",
        (
            rf"sehr\s+gut{_ENDINGS}",
            f"flie(?:ß|ss)end{_ENDINGS}",
            f"hervorragend{_ENDINGS}",
            f"ausgezeichnet{_ENDINGS}",
            r"very\s+good",
            "fluent(?:ly)?",
            "fluency",
        ),
    ),
    ("B2", (f"gut{_ENDINGS}", "good")),
    (
        "A2",
        (
            "grundkenntnissen?",
            "basiskenntnissen?",
            r"ersten?\s+kenntnissen?",
            "basic",
        ),
    ),
)

_LETTER = r"[^\W\d_]"
_LETTER_OR_DIGIT = r"[^\W_]"

# The two patterns as text, so the ad tokenizer reads levels the same way.
# "C1-Niveau", "B2+", "B2/C1", "(C1)"; not "C1E", a driving-licence class.
CODE = rf"(?<!{_LETTER_OR_DIGIT})[ABC][12](?!{_LETTER_OR_DIGIT})"
# One named group per level. A match starts at the first word of a wording,
# so "sehr gute" is found as C1 before its "gute" could be found as B2, and
# "business fluent" as C2 before "fluent".
WORDING = "|".join(
    f"(?P<{level}>(?<!{_LETTER})(?:{'|'.join(forms)})(?!{_LETTER}))"
    for level, forms in WORDINGS
)
_CODE = re.compile(CODE, re.IGNORECASE)
_WORDING = re.compile(WORDING, re.IGNORECASE)
_BY_NAME: dict[str | None, Level] = {level: level for level in LEVELS}


def rank(level: Level) -> int:
    """0 for A1 up to 5 for C2."""
    return LEVELS.index(level)


def lowest(levels: Iterable[Level]) -> Level:
    """The lowest of ``levels``, which must not be empty."""
    return min(levels, key=rank)


def codes_in(text: str) -> list[Level]:
    """The CEFR codes in ``text``, in order."""
    normalized = unicodedata.normalize("NFKC", text)
    return [_BY_NAME[match.group().upper()] for match in _CODE.finditer(normalized)]


def wordings_in(text: str) -> list[Level]:
    """The levels of the table wordings in ``text``, in order."""
    normalized = unicodedata.normalize("NFKC", text)
    return [_BY_NAME[match.lastgroup] for match in _WORDING.finditer(normalized)]


def level_from_text(text: str) -> Level | None:
    """The level a text states: the lowest code, else the lowest wording,
    else None (unclear)."""
    codes = codes_in(text)
    if codes:
        return lowest(codes)
    wordings = wordings_in(text)
    if wordings:
        return lowest(wordings)
    return None
