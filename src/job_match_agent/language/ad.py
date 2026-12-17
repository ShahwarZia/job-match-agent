"""The language requirements of a job ad, found by code.

A level binds to a language group only when it stands directly before it
("Sehr gute│Deutschkenntnisse"), across a fixed bridge ("Gute
Kommunikationsfähigkeiten in│Deutsch", "Fluent in oral and written│English")
or directly after it, read while the words fit a fixed grammar: fillers,
qualifiers, codes, wordings and a bracket ("Deutsch mindestens auf dem
Niveau C1", "Deutschkenntnisse in Wort und Schrift (C1)"). Reading stops at
the first word outside it, so a heading glued onto a requirement is never
read for its level. A level that stands directly before a language belongs
to that language, not to the one before it.

Per language: the lowest required code, else the lowest required wording,
else unclear. Levels marked optional ("idealerweise C1") give a second,
optional requirement. An optional word elsewhere in the clause makes the
requirement optional; a negation, or languages joined by "oder", "bzw." or
"or", make it unclear. An unclear requirement is dropped when the same
language has a known level with the same optional flag.
"""

from collections.abc import Iterable, Sequence
from typing import NamedTuple

from job_match_agent.language.levels import Level, lowest
from job_match_agent.language.mentions import (
    MAX_RANGE,
    Group,
    find_groups,
    is_range,
)
from job_match_agent.language.names import LanguageName
from job_match_agent.language.sentences import split_sentences
from job_match_agent.language.tokens import Token, tokenize

MAX_SENTENCE_CHARS = 300  # a hostile ad can have a 100,000-character line
MAX_AFTER = 24  # tokens read after a group
MAX_BRACKET = 16  # tokens read inside a bracket after a group
MAX_MODES = 4  # "schriftliche und mündliche": mode words before a language
_CLAUSE_ENDS = frozenset({",", ";", ":"})


class Requirement(NamedTuple):
    language: LanguageName
    level: Level | None  # None: unclear
    optional: bool
    sentence: str  # cut to MAX_SENTENCE_CHARS


class _Found(NamedTuple):
    level: Level
    code: bool
    optional: bool


class _Bound(NamedTuple):
    """A group's levels before clauses are known."""

    group: Group
    found: tuple[tuple[_Found, ...], ...]  # per member: before and after


def ad_requirements(description: str | None) -> list[Requirement]:
    """The requirements of a whole ad, in ad order, without repeats."""
    if not description:
        return []
    return _merge(
        requirement
        for sentence in split_sentences(description)
        for requirement in sentence_requirements(sentence)
    )


def sentence_requirements(sentence: str) -> list[Requirement]:
    """The requirements of one sentence, in the order of their languages."""
    tokens = tokenize(sentence)
    groups = find_groups(tokens)
    starts = {member.index for group in groups for member in group.members}
    bound: list[_Bound] = []
    consumed: set[int] = set()  # optional words that belong to one level
    for group in groups:
        after, used = _after(tokens, group.end, starts)
        consumed |= used
        shared = _before(tokens, group.members[0].index)
        befores = [_found(own) if own else shared for own in group.own]
        if any(m.counts for m in group.members) or (
            any(m.english for m in group.members) and (after or any(befores))
        ):
            bound.append(_Bound(group, tuple(b + after for b in befores)))
    clause = _clauses(tokens, {i for b in bound for i in b.group.commas})
    optional = {
        clause[i]
        for i, token in enumerate(tokens)
        if token.kind == "marker" and i not in consumed
    }
    negated = {clause[i] for i, t in enumerate(tokens) if t.kind == "negation"}
    text = _cut(sentence)
    requirements: list[Requirement] = []
    for group, found in bound:
        for member, levels in zip(group.members, found, strict=True):
            in_clause = clause[member.index]
            is_optional = in_clause in optional
            if group.either or in_clause in negated:
                requirements.append(
                    Requirement(member.language, None, is_optional, text)
                )
                continue
            required = _pick(f for f in levels if not f.optional)
            requirements.append(
                Requirement(member.language, required, is_optional, text)
            )
            extra = _pick(f for f in levels if f.optional)
            if extra is not None:
                requirements.append(Requirement(member.language, extra, True, text))
    return _merge(requirements)


def _before(tokens: list[Token], index: int) -> tuple[_Found, ...]:
    """The levels that end directly before ``tokens[index]``, across at most
    one bridge: [mode words] [skill noun] [in|of] [the|der] [mode words]."""
    position = index - 1
    if position >= 0 and tokens[position].text == "-":
        position -= 1  # "C1-Deutschkenntnisse"
    position = _skip_modes(tokens, position)
    bridge = position
    for _ in range(2):  # "of the", "in der"
        if position >= 0 and tokens[position].kind == "prep":
            position -= 1
    if position >= 0 and tokens[position].kind == "skill":
        position -= 1
    if position != bridge:  # mode words before the bridge too
        position = _skip_modes(tokens, position)
    return _found(_levels_ending_at(tokens, position))


def _skip_modes(tokens: list[Token], position: int) -> int:
    """Back over "schriftliche und mündliche", "oral and written"; a filler
    such as "written and spoken" is one token."""
    for _ in range(MAX_MODES):
        if position < 0 or tokens[position].kind not in ("mode", "filler"):
            break
        position -= 1
        joined = position >= 0 and (
            tokens[position].kind == "and" or tokens[position].text == ","
        )
        if joined and position >= 1 and tokens[position - 1].kind == "mode":
            position -= 1
    return position


def _levels_ending_at(tokens: list[Token], end: int) -> tuple[Token, ...]:
    """The level range that ends at ``end``: "gute bis sehr gute", "B2/C1"."""
    if end < 0 or tokens[end].kind != "level":
        return ()
    start = end
    for _ in range(MAX_RANGE - 1):
        if not (
            start >= 2
            and is_range(tokens[start - 1])
            and tokens[start - 2].kind == "level"
        ):
            break
        start -= 2
    return tuple(tokens[start : end + 1 : 2])


def _after(
    tokens: list[Token], start: int, starts: set[int]
) -> tuple[tuple[_Found, ...], set[int]]:
    """The levels read after a group, and the optional words they used."""
    found: list[_Found] = []
    used: set[int] = set()
    marker: int | None = None  # an optional word waiting for its level
    position = start
    end = min(len(tokens), start + MAX_AFTER)
    for _ in range(MAX_AFTER):
        if position >= end:
            break
        token = tokens[position]
        if token.kind == "level" and token.level is not None:
            if position + 1 in starts:
                break  # "Deutsch gute Englischkenntnisse": it belongs to the next
            found.append(_Found(token.level, token.code, marker is not None))
            if marker is not None:
                used.add(marker)
                marker = None
        elif (
            token.kind == "marker"
            and marker is None
            and _level_follows(tokens, position + 1, end)
        ):
            marker = position
        elif token.text == "(":
            closed = _bracket(tokens, position, found, used)
            if closed is None:
                break
            position = closed
            continue
        elif token.text == "," and _text_kind(tokens, position + 1) in (
            "marker",
            "qualifier",
        ):
            pass  # ", idealerweise C1"
        elif not (
            token.kind in ("filler", "qualifier") or token.text in ("+", "/", ":")
        ) and not is_range(token):
            break
        position += 1
    return tuple(found), used


def _level_follows(tokens: list[Token], start: int, end: int) -> bool:
    """A level comes after ``start``, with only qualifiers between."""
    for position in range(start, end):
        if tokens[position].kind != "qualifier":
            return tokens[position].kind == "level"
    return False


def _bracket(
    tokens: list[Token], start: int, found: list[_Found], used: set[int]
) -> int | None:
    """Read the bracket at ``start``: every level counts, optional in the
    comma part that holds an optional word. Returns the token after ")", or
    None if the bracket does not close within MAX_BRACKET tokens."""
    inside: list[_Found] = []
    part: list[Token] = []
    marker: int | None = None
    for position in range(start + 1, min(len(tokens), start + 1 + MAX_BRACKET)):
        token = tokens[position]
        if token.text in (",", ")"):
            inside += _found(tuple(part), optional=marker is not None)
            if part and marker is not None:
                used.add(marker)
            part, marker = [], None
            if token.text == ")":
                found += inside
                return position + 1
        elif token.kind == "level":
            part.append(token)
        elif token.kind == "marker":
            marker = position
    return None


def _clauses(tokens: list[Token], list_commas: set[int]) -> list[int]:
    """The clause number of each token. A clause ends at ",", ";" or ":",
    but not at a comma in a list of languages."""
    clause = 0
    numbers: list[int] = []
    for position, token in enumerate(tokens):
        if token.text in _CLAUSE_ENDS and position not in list_commas:
            clause += 1
        numbers.append(clause)
    return numbers


def _found(levels: Sequence[Token], *, optional: bool = False) -> tuple[_Found, ...]:
    return tuple(
        _Found(token.level, token.code, optional)
        for token in levels
        if token.level is not None
    )


def _pick(found: Iterable[_Found]) -> Level | None:
    """The lowest code, else the lowest wording, else None."""
    items = list(found)
    codes = [f.level for f in items if f.code]
    if codes:
        return lowest(codes)
    if items:
        return lowest(f.level for f in items)
    return None


def _merge(requirements: Iterable[Requirement]) -> list[Requirement]:
    """Drop exact repeats, and unclear requirements where the same language
    has a known level with the same optional flag. Keeps the order."""
    items = list(requirements)
    known = {(r.language, r.optional) for r in items if r.level is not None}
    seen: set[tuple[LanguageName, Level | None, bool]] = set()
    kept: list[Requirement] = []
    for requirement in items:
        language, level, optional, _ = requirement
        if level is None and (language, optional) in known:
            continue
        if (language, level, optional) not in seen:
            seen.add((language, level, optional))
            kept.append(requirement)
    return kept


def _text_kind(tokens: list[Token], index: int) -> str:
    return tokens[index].kind if index < len(tokens) else ""


def _cut(sentence: str) -> str:
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return sentence
    return sentence[: MAX_SENTENCE_CHARS - 1].rstrip() + "…"
