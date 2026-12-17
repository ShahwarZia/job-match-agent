"""Normalising an ad sentence and splitting it into classified tokens.

Every word list here is closed: a word that is not listed is a plain
``word``. Multi-word entries ("sehr gute", "in Wort und Schrift", "von
Vorteil") are one token. Ad text is untrusted input, so the tokenizer is one
regex pass over fixed words without nested quantifiers: linear in the text.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from job_match_agent.language.levels import CODE, LEVELS, WORDING, Level

# Dashes that NFKC leaves apart from "-" (it turns U+2011 into U+2010), and
# the soft hyphen, which is invisible and would split a word in two.
_DASHES = str.maketrans(
    {
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "―": "-",
        "−": "-",
        "­": None,
    }
)

# A plain alias, not a ``type`` statement, like the rating's Fit.
Kind = Literal[
    "level",  # a CEFR code or a wording from the table
    "filler",  # stands between a language and its level: "in Wort und Schrift"
    "marker",  # makes a requirement optional
    "negation",
    "and",  # joins languages
    "or",  # joins languages so that one of them is enough
    "qualifier",  # stands before or after a level: "mindestens", "Niveau"
    "skill",  # a noun the level is about: "Kommunikationsfähigkeiten in"
    "mode",  # "schriftlich", "written"
    "prep",  # "in", "of", "the", "der", "die"
    "word",
    "punct",
]

_E = "(?:en|er|es|em|e)?"  # adjective endings
_WORDS: tuple[tuple[Kind, tuple[str, ...]], ...] = (
    (
        "filler",
        (
            r"in\s+wort\s+und\s+schrift",
            r"in\s+schrift\s+und\s+wort",
            r"written\s+and\s+spoken",
            r"spoken\s+and\s+written",
        ),
    ),
    (
        "marker",
        (
            r"von\s+vorteil",
            f"wünschenswert{_E}",
            "idealerweise",
            "gerne?",
            r"ein\s+plus",
            "pluspunkt",
            r"a\s+plus",
            r"nice\s+to\s+have",
        ),
    ),
    ("negation", ("nicht", "keinerlei", f"kein{_E}", "ohne", "not", "no", "without")),
    ("and", ("und", "sowie", r"als\s+auch", "and", r"as\s+well\s+as")),
    ("or", ("oder", r"bzw\.?", "or")),
    (
        "qualifier",
        (
            "mindestens",
            r"mind\.?",
            r"min\.?",
            r"at\s+least",
            "auf",
            "dem",
            "einem",
            "niveau",
            "sprachniveau",
            "level",
            "als",
        ),
    ),
    (
        "skill",
        (
            r"kommunikative\s+fähigkeiten",
            "kommunikationsfähigkeit(?:en)?",
            "sprachkenntnisse",
            "kenntnisse",
            r"communication\s+skills",
            "skills",
            "knowledge",
        ),
    ),
    (
        "mode",
        (f"schriftlich{_E}", f"mündlich{_E}", "written", "spoken", "oral", "verbal"),
    ),
    ("prep", ("in", "of", "the", "der", "die")),
)

_WORD_EDGE = r"[^\W_]"  # a letter or digit
_TOKEN = re.compile(
    "|".join(
        [
            f"(?P<code>{CODE})",
            WORDING,
            *(
                f"(?P<{kind}>(?<!{_WORD_EDGE})(?:{'|'.join(words)})(?!{_WORD_EDGE}))"
                for kind, words in _WORDS
            ),
            rf"(?P<word>{_WORD_EDGE}+)",
            r"(?P<punct>[^\w\s])",
        ]
    ),
    re.IGNORECASE,
)
_LEVEL_GROUPS: dict[str, Level] = {level: level for level in LEVELS}
_PLAIN: tuple[Kind, ...] = ("word", "punct")
_KINDS: dict[str, Kind] = {kind: kind for kind in (*(k for k, _ in _WORDS), *_PLAIN)}


@dataclass(frozen=True, slots=True)
class Token:
    kind: Kind
    text: str  # casefolded
    level: Level | None = None  # for kind "level"
    code: bool = False  # the level is a CEFR code, not a wording


def normalize(sentence: str) -> str:
    """NFKC, every dash as "-", no soft hyphen, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", sentence).translate(_DASHES)
    return " ".join(text.split())


def tokenize(sentence: str) -> list[Token]:
    """The tokens of ``sentence`` after ``normalize``, in order."""
    tokens: list[Token] = []
    for match in _TOKEN.finditer(normalize(sentence)):
        group = match.lastgroup
        text = match.group().casefold()
        if group == "code":
            tokens.append(Token("level", text, _LEVEL_GROUPS[text.upper()], True))
        elif group in _LEVEL_GROUPS:
            tokens.append(Token("level", text, _LEVEL_GROUPS[group]))
        else:
            tokens.append(Token(_KINDS[str(group)], text))
    return tokens
