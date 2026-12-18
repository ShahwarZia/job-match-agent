"""The language requirements of a job ad, found by code.

Which levels bind to which language is read in ``binding.py``. Per
language: the lowest required code, else the lowest required wording, else
unclear. Levels marked optional ("idealerweise C1") give a second,
optional requirement. An optional word elsewhere in the clause makes the
requirement optional; a negation, or languages joined by "oder", "bzw." or
"or", make it unclear. An unclear requirement is dropped when the same
language has a known level with the same optional flag.
"""

from collections.abc import Iterable
from typing import NamedTuple

from job_match_agent.language.binding import _after, _before, _Found, _found
from job_match_agent.language.levels import Level, lowest
from job_match_agent.language.mentions import Group, find_groups
from job_match_agent.language.names import LanguageName
from job_match_agent.language.sentences import split_sentences
from job_match_agent.language.tokens import Token, tokenize

MAX_SENTENCE_CHARS = 300  # a hostile ad can have a 100,000-character line
_CLAUSE_ENDS = frozenset({",", ";", ":"})


class Requirement(NamedTuple):
    language: LanguageName
    level: Level | None  # None: unclear
    optional: bool
    sentence: str  # cut to MAX_SENTENCE_CHARS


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


def _cut(sentence: str) -> str:
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return sentence
    return sentence[: MAX_SENTENCE_CHARS - 1].rstrip() + "…"
