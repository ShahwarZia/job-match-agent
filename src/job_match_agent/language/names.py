"""The languages common in German job ads, and the words that name them.

Each language has German stems, which name it inside any word
("Deutschkenntnisse", "Fachenglisch", "Hochdeutsch"), and English names, which
name it only as whole words ("fluent German"). A stem followed by "land"
never counts: "Deutschland" names a country.

``broad_languages`` is the deliberately broad match used to collect dataset
sentences: it also finds "Deutsche Bahn" or "norddeutschen", which the
labeler marks as no requirement. Requirements in an ad need a language
context on top of it.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

# A plain alias, not a ``type`` statement, like the rating's Fit.
LanguageName = Literal[
    "German",
    "English",
    "French",
    "Spanish",
    "Italian",
    "Dutch",
    "Polish",
    "Russian",
    "Ukrainian",
    "Turkish",
    "Arabic",
    "Danish",
    "Swedish",
    "Portuguese",
    "Chinese",
]


@dataclass(frozen=True)
class LanguageForms:
    """One language and the words that name it."""

    name: LanguageName
    german: tuple[str, ...]  # lower-case stems, matched inside any word
    english: tuple[str, ...]  # matched as whole words only


LANGUAGES: tuple[LanguageForms, ...] = (
    LanguageForms("German", ("deutsch",), ("German",)),
    LanguageForms("English", ("englisch",), ("English",)),
    LanguageForms("French", ("französisch",), ("French",)),
    LanguageForms("Spanish", ("spanisch",), ("Spanish",)),
    LanguageForms("Italian", ("italienisch",), ("Italian",)),
    LanguageForms("Dutch", ("niederländisch", "holländisch"), ("Dutch",)),
    LanguageForms("Polish", ("polnisch",), ("Polish",)),
    LanguageForms("Russian", ("russisch",), ("Russian",)),
    LanguageForms("Ukrainian", ("ukrainisch",), ("Ukrainian",)),
    LanguageForms("Turkish", ("türkisch",), ("Turkish",)),
    LanguageForms("Arabic", ("arabisch",), ("Arabic",)),
    LanguageForms("Danish", ("dänisch",), ("Danish",)),
    LanguageForms("Swedish", ("schwedisch",), ("Swedish",)),
    LanguageForms("Portuguese", ("portugiesisch",), ("Portuguese",)),
    # "Mandarin" only as a whole word: as a stem it would match "Mandarine".
    LanguageForms("Chinese", ("chinesisch",), ("Chinese", "Mandarin")),
)

_LETTER = r"[^\W\d_]"


def _alternative(forms: LanguageForms) -> str:
    """One named group per language, so a match tells its language."""
    stems = [rf"{re.escape(stem)}(?!land)" for stem in forms.german]
    names = [rf"(?<!{_LETTER}){re.escape(name)}(?!{_LETTER})" for name in forms.english]
    return f"(?P<{forms.name}>{'|'.join(stems + names)})"


# Fixed words in one alternation, no nested quantifiers: linear in the text.
_BROAD = re.compile("|".join(_alternative(f) for f in LANGUAGES), re.IGNORECASE)
_BY_GROUP: dict[str | None, LanguageName] = {f.name: f.name for f in LANGUAGES}


def broad_languages(text: str) -> list[LanguageName]:
    """The languages ``text`` names, each once, in order of first mention."""
    found: dict[LanguageName, None] = {}
    for match in _BROAD.finditer(unicodedata.normalize("NFKC", text)):
        found[_BY_GROUP[match.lastgroup]] = None
    return list(found)


def language_from_name(name: str) -> LanguageName | None:
    """The language a profile's language name stands for, in German or
    English ("Deutsch" and "German" are both German). None when the name
    names no known language or more than one."""
    found = broad_languages(name)
    return found[0] if len(found) == 1 else None
