"""Where a sentence names a language as a requirement, and which languages
are named together.

A German stem names a language in a "-kenntnisse" compound
("Deutschkenntnisse", "Englisch-Kenntnisse"), as the noun ("Deutsch",
"Fachenglisch") or as an adjective before "Sprach-" ("deutscher Sprache").
"Deutschland", "Deutsche Bahn" or "deutschen Arbeitsmarkt" name none. An
English name ("German") counts with a head word after it ("German language
skills"); without one it counts only when a level is bound to it, which
``ad.py`` decides: "a German company" names no requirement.

Languages joined directly by "und", "sowie", "oder", "/" or a hanging
hyphen ("Deutsch- und Englischkenntnisse") form a group, and so do commas in
a list that such a word closes ("Englisch, Polnisch oder Russisch"); between
two members may stand only "in" or an article and the member's own level
("Deutsch- und gute Englischkenntnisse").
"""

import re
from dataclasses import dataclass

from job_match_agent.language.names import LANGUAGES, LanguageName
from job_match_agent.language.tokens import Token

MAX_MEMBERS = 8  # a longer list starts a new group: the scan stays bounded
MAX_RANGE = 3  # levels in one range: "B2/C1", "gute bis sehr gute"

_STEMS: dict[str, LanguageName] = {
    stem: forms.name for forms in LANGUAGES for stem in forms.german
}
_STEM = re.compile(f"(?:{'|'.join(map(re.escape, _STEMS))})(?!land)")
_ENGLISH: dict[str, LanguageName] = {
    name.casefold(): forms.name for forms in LANGUAGES for name in forms.english
}
_ENGLISH_HEADS = frozenset(
    {"language", "languages", "skills", "knowledge", "speaker", "speakers"}
)
_ADJECTIVE_ENDINGS = frozenset({"e", "en", "er", "es", "em"})
_RANGES = frozenset({"bis", "-", "/"})


@dataclass(frozen=True)
class Mention:
    language: LanguageName
    index: int  # the token that names the language
    end: int  # the token after the mention and its head words
    counts: bool  # names a requirement on its own
    english: bool  # an English name: counts with a bound level too


@dataclass(frozen=True)
class Group:
    members: tuple[Mention, ...]
    own: tuple[tuple[Token, ...], ...]  # each member's own levels; () if none
    either: bool  # joined by "oder", "bzw." or "or"
    commas: frozenset[int]  # list commas between members: no clause ends there
    end: int  # the token after the last member


def find_groups(tokens: list[Token]) -> list[Group]:
    """The language groups of a sentence, in order."""
    mentions = [m for i in range(len(tokens)) if (m := _mention(tokens, i))]
    starts = {mention.index: mention for mention in mentions}
    groups: list[Group] = []
    next_free = 0  # members of a group are consecutive mentions
    for position, mention in enumerate(mentions):
        if position >= next_free:
            groups.append(_group(tokens, mention, starts))
            next_free = position + len(groups[-1].members)
    return groups


def is_range(token: Token) -> bool:
    """A word that joins two levels into a range: "bis", "-", "/", "oder"."""
    return token.text in _RANGES or token.kind == "or"


def levels_from(tokens: list[Token], start: int) -> tuple[Token, ...]:
    """The level range that starts at ``start``, or () if none does."""
    found: list[Token] = []
    position = start
    for _ in range(MAX_RANGE):
        if position >= len(tokens) or tokens[position].kind != "level":
            break
        found.append(tokens[position])
        if position + 2 < len(tokens) and is_range(tokens[position + 1]):
            position += 2
        else:
            break
    return tuple(found)


def _mention(tokens: list[Token], index: int) -> Mention | None:
    token = tokens[index]
    if token.kind != "word":
        return None
    if token.text in _ENGLISH:
        heads = 0  # "German language skills": two head words
        for offset in range(1, 3):
            if _text_at(tokens, index + offset) not in _ENGLISH_HEADS:
                break
            heads = offset
        return Mention(_ENGLISH[token.text], index, index + 1 + heads, heads > 0, True)
    match = _STEM.search(token.text)
    if match is None:
        return None
    language = _STEMS[match.group()]
    rest = token.text[match.end() :]
    if rest.startswith("kenntnis"):
        return Mention(language, index, index + 1, True, False)
    if rest in _ADJECTIVE_ENDINGS:
        head = _text_at(tokens, index + 1).startswith("sprach")
        return Mention(language, index, index + 1 + int(head), head, False)
    if rest:
        return None  # "Deutschkurs", "deutschsprachig"
    return Mention(language, index, _noun_end(tokens, index), True, False)


def _noun_end(tokens: list[Token], index: int) -> int:
    """After "Deutsch", "Deutsch-Kenntnisse", or the hyphen of "Deutsch- und"."""
    if _text_at(tokens, index + 1) != "-":
        return index + 1
    if _text_at(tokens, index + 2).startswith("kenntnis"):
        return index + 3
    if index + 2 < len(tokens) and _is_connector(tokens[index + 2]):
        return index + 2
    return index + 1


def _group(tokens: list[Token], first: Mention, starts: dict[int, Mention]) -> Group:
    members = [first]
    own: list[tuple[Token, ...]] = [()]
    joins: list[range] = []  # the tokens between each member and the next
    for _ in range(MAX_MEMBERS - 1):
        position = members[-1].end
        if position >= len(tokens) or not _is_connector(tokens[position]):
            break
        connector = position
        if tokens[connector].text == "," and any(
            tokens[i].kind in ("and", "or") for join in joins for i in join
        ):
            break  # a list's commas come before its "und": "A und B, C" is two
        position += 1
        if position < len(tokens) and _is_connector(tokens[position]):
            position += 1  # "Englisch, Polnisch, oder Russisch"
        if position < len(tokens) and tokens[position].kind == "prep":
            position += 1  # "in Deutsch und in Englisch"
        levels = levels_from(tokens, position)
        if levels:
            position += 2 * len(levels) - 1
        member = starts.get(position)
        if member is None:
            break
        members.append(member)
        own.append(levels)
        joins.append(range(connector, member.index))
    # A comma joins only in a list that "und", "oder" or the like closes:
    # in "Sehr gute Deutschkenntnisse, Englisch von Vorteil" it ends a clause.
    for _ in range(len(joins)):
        if any(tokens[i].kind in ("and", "or") for i in joins[-1]) or all(
            tokens[i].text != "," for i in joins[-1]
        ):
            break
        joins.pop()
    count = len(joins) + 1
    return Group(
        members=tuple(members[:count]),
        own=tuple(own[:count]),
        either=any(tokens[i].kind == "or" for join in joins for i in join),
        commas=frozenset(i for join in joins for i in join if tokens[i].text == ","),
        end=members[count - 1].end,
    )


def _is_connector(token: Token) -> bool:
    return token.kind in ("and", "or") or token.text in (",", "/", "&")


def _text_at(tokens: list[Token], index: int) -> str:
    return tokens[index].text if index < len(tokens) else ""
